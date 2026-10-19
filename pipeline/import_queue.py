#!/usr/bin/env python3
"""Pull the images in Ozone's CURRENT moderation queue into the manifest.

Not the same job as import_ozone.py, which reads moderation_event -- the
historical record of what was reported and labelled, for training data. Reports
there never carry subjectBlobCids (a dry run matched 20,000 events and
recovered 0 images), so that path needs an AppView round trip per post.

The queue is moderation_subject_status: current state, one row per subject, and
its blobCids column IS populated. So the images in the open and appealed queue
are reachable directly, with no resolution step.

Buckets mirror import_ozone's naming so the two can coexist:

    ozone-reported   reviewState = reviewOpen
    ozone-appeal     appealed, which Ozone keeps in reviewEscalated

Appeals are deliberately a separate bucket. They are the strongest
false-positive signal there is -- somebody actively disputing a label -- and
the sorter should be able to show them on their own.

Images are fetched at feed_fullsize rather than the feed_thumbnail that
import_ozone uses, because these exist to be looked at: the sorter's zoom is
the thing that settles a borderline tile, and a thumbnail upscales to mush.

    export OZONE_DB_URL=postgres://postgres:pass@127.0.0.1:15432/ozone
    python import_queue.py                  # dry run
    python import_queue.py --apply
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

from manifest import connect, default_db, default_images, image_path  # noqa: E402

CDN = "https://cdn.bsky.app/img/feed_fullsize/plain/{did}/{cid}@jpeg"

B_REPORT = "ozone-reported"
B_APPEAL = "ozone-appeal"

OPEN = "tools.ozone.moderation.defs#reviewOpen"

# Both halves of the queue in one pass. A subject can be open AND appealed; the
# CASE puts appeals first because the appeal is the more specific signal.
SQL = """
SELECT did,
       "recordPath",
       "blobCids",
       "updatedAt",
       CASE WHEN appealed IS TRUE THEN %(appeal)s ELSE %(report)s END AS bucket
  FROM moderation_subject_status
 WHERE "recordPath" LIKE 'app.bsky.feed.post/%%'
   AND "blobCids" IS NOT NULL
   AND jsonb_array_length("blobCids") > 0
   AND (appealed IS TRUE OR "reviewState" = %(open)s)
 ORDER BY (appealed IS TRUE) DESC, "updatedAt" DESC
 LIMIT %(limit)s
"""


# What Ozone currently has on a subject. The label table is append-only and a
# negation is another row, so "current" is the newest row per (uri, val) with
# neg = false.
#
# Values are kept RAW, not mapped to model classes. Some live labels are
# retired classes -- newsmedia-screenshot is still applied to appealed posts --
# and a retired value has no class to map to. Negating it needs the value
# exactly as published, so the mapping never happens on this side.
LABEL_SQL = """
SELECT uri, val, cid FROM (
  SELECT uri, val, neg, cid,
         row_number() OVER (PARTITION BY uri, val
                            ORDER BY cts DESC, id DESC) AS rn
    FROM label
   WHERE uri = ANY(%(uris)s)
) t
WHERE rn = 1 AND neg = false
"""

LABEL_SCHEMA = """
-- The labels Ozone currently has on the subject each image belongs to.
-- Without this the sync has nothing to diff against: it would compare the
-- human's verdict to the CLASSIFIER's proposal, and an appeal whose label the
-- model no longer predicts would emit no negation at all -- clearing nothing.
CREATE TABLE IF NOT EXISTS ozone_labels (
    cid        TEXT PRIMARY KEY,
    uri        TEXT NOT NULL,
    vals       TEXT NOT NULL,     -- JSON list of raw published label values
    record_cid TEXT,              -- the POST's cid, for emitEvent's strongRef
    fetched_at TEXT NOT NULL
);
"""


def labels_for(url: str, uris: list[str]) -> dict[str, dict]:
    """{subject uri: {"vals": [...], "record_cid": str|None}}.

    record_cid matters as much as the labels. emitEvent's strongRef needs the
    POST's cid, and the manifest only stores blob cids -- the first attempt
    resolved it through com.atproto.repo.getRecord and every call failed with
    XRPCNotSupported, because moderate.py's client sets an atproto_labeler
    proxy header and Ozone does not implement repo methods.

    Ozone already knows the cid it labelled, so taking it from the label row
    removes the network call and the proxy problem together.
    """
    import psycopg
    out: dict[str, dict] = {}
    if not uris:
        return out
    with psycopg.connect(url, connect_timeout=15) as conn:
        with conn.cursor() as cur:
            # Batched: ANY() with several thousand uris in one statement makes
            # a needlessly large plan.
            for i in range(0, len(uris), 1000):
                cur.execute(LABEL_SQL, {"uris": uris[i:i + 1000]})
                for uri, val, cid in cur:
                    e = out.setdefault(uri, {"vals": [], "record_cid": None})
                    e["vals"].append(val)
                    if cid and not e["record_cid"]:
                        e["record_cid"] = cid
    return out


def rows_from_ozone(url: str, limit: int) -> list[dict]:
    try:
        import psycopg
    except ImportError:
        sys.exit("pip install 'psycopg[binary]'")

    out = []
    with psycopg.connect(url, connect_timeout=15) as conn:
        with conn.cursor() as cur:
            cur.execute(SQL, {"open": OPEN, "appeal": B_APPEAL,
                              "report": B_REPORT, "limit": limit})
            for did, record_path, blobs, updated, bucket in cur:
                if isinstance(blobs, str):
                    try:
                        blobs = json.loads(blobs)
                    except Exception:
                        continue
                rkey = str(record_path).split("/", 1)[-1]
                out.append({
                    "did": did, "rkey": rkey,
                    "uri": f"at://{did}/app.bsky.feed.post/{rkey}",
                    "blobs": [str(b) for b in (blobs or [])],
                    "updated": updated, "bucket": bucket,
                })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--images", default=default_images())
    p.add_argument("--url", default=os.getenv("OZONE_DB_URL"))
    p.add_argument("--limit", type=int, default=20000)
    p.add_argument("--apply", action="store_true",
                   help="download and write; without it this is a dry run")
    p.add_argument("--delay", type=float, default=0.05,
                   help="seconds between CDN fetches")
    args = p.parse_args()

    if not args.url:
        sys.exit("set OZONE_DB_URL or pass --url")

    rows = rows_from_ozone(args.url, args.limit)
    print(f"queue subjects with images: {len(rows)}")

    db = connect(args.db)
    have = {r[0] for r in db.execute("SELECT cid FROM images")}

    # One blob can appear under several subjects; the manifest is keyed on the
    # blob cid, so collapse before counting anything.
    wanted: dict[str, dict] = {}
    for r in rows:
        for cid in r["blobs"]:
            wanted.setdefault(cid, r)

    new = {c: r for c, r in wanted.items() if c not in have}
    by_bucket: dict[str, int] = {}
    for r in new.values():
        by_bucket[r["bucket"]] = by_bucket.get(r["bucket"], 0) + 1

    print(f"distinct blobs referenced: {len(wanted)}")
    print(f"  already in the manifest:  {len(wanted) - len(new)}")
    print(f"  would import:             {len(new)}")
    for b, n in sorted(by_bucket.items(), key=lambda kv: -kv[1]):
        print(f"      {b:16} {n}")

    if not args.apply:
        print("\ndry run -- nothing downloaded, nothing written. Use --apply.")
        return

    import requests
    session = requests.Session()
    images_root = Path(args.images)
    now = datetime.now(timezone.utc).isoformat()

    # Labels are refreshed on every --apply even when no new image arrives:
    # a moderator may have acted since the last run, and a stale `applied` set
    # would make the sync negate a label that is already gone.
    ok = miss = 0
    t0 = time.time()
    for i, (cid, r) in enumerate(new.items(), 1):
        dest = image_path(images_root, cid)
        if not dest.exists():
            try:
                resp = session.get(CDN.format(did=r["did"], cid=cid), timeout=20)
                if resp.status_code != 200 or not resp.content:
                    miss += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(resp.content)
            except Exception:
                miss += 1
                continue
            time.sleep(args.delay)

        db.execute(
            "INSERT OR IGNORE INTO images "
            "(cid, did, rkey, post_uri, path, bytes, harvested_at, bucket) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (cid, r["did"], r["rkey"], r["uri"],
             str(dest.relative_to(images_root)), dest.stat().st_size,
             now, r["bucket"]))
        ok += 1
        if ok % 50 == 0:
            db.commit()
            el = time.time() - t0
            rate = i / el if el else 0
            print(f"\r  {i}/{len(new)}  imported {ok}  missing {miss}  "
                  f"eta {(len(new)-i)/rate/60 if rate else 0:4.1f}m",
                  end="", flush=True)
    db.commit()
    print()
    print(f"imported {ok}, {miss} not retrievable from the CDN "
          f"(deleted posts, or blobs the CDN never cached)")

    # Record what Ozone currently has on each subject. This is what the sync
    # diffs the human's verdict against -- see LABEL_SCHEMA.
    db.executescript(LABEL_SCHEMA)
    # CREATE TABLE IF NOT EXISTS will not add a column to a table that already
    # exists, so migrate one written before record_cid was captured.
    if "record_cid" not in {r[1] for r in db.execute(
            "PRAGMA table_info(ozone_labels)")}:
        db.execute("ALTER TABLE ozone_labels ADD COLUMN record_cid TEXT")
        db.commit()
    uris = sorted({r["uri"] for r in wanted.values()})
    print(f"fetching current Ozone labels for {len(uris)} subjects")
    applied = labels_for(args.url, uris)
    now2 = datetime.now(timezone.utc).isoformat()
    db.executemany(
        "INSERT OR REPLACE INTO ozone_labels "
        "(cid, uri, vals, record_cid, fetched_at) VALUES (?,?,?,?,?)",
        [(cid, r["uri"],
          json.dumps(sorted(applied.get(r["uri"], {}).get("vals", []))),
          applied.get(r["uri"], {}).get("record_cid"),
          now2)
         for cid, r in wanted.items()])
    db.commit()
    labelled = sum(1 for u in uris if applied.get(u, {}).get("vals"))
    with_cid = sum(1 for u in uris if applied.get(u, {}).get("record_cid"))
    print(f"  {labelled} of {len(uris)} subjects currently carry a label")
    print(f"  {with_cid} have a record cid (no getRecord call needed at sync)")
    print("next: score_corpus.py --only-missing, then review in the sorter")


if __name__ == "__main__":
    main()

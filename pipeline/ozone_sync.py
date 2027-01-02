#!/usr/bin/env python3
"""Drain reviewed sorter decisions into Ozone.

Kept out of the sorter's request path on purpose. Review runs at a keystroke
per screen; Ozone emits are network calls that rate-limit and occasionally
fail. Coupling them would mean the operator's speed is capped by Bluesky's API
and a slow Ozone stalls review. Decisions land in sqlite immediately and this
catches up afterwards, so Ozone being down costs nothing.

ONLY DIFFERENCES ARE EMITTED. The live worker already published whatever the
classifier fired above threshold, so a human confirming that label changes
nothing in Ozone and emitting it would just be thousands of redundant events in
the mod log. Per image:

    to_create = decided - proposed      a label the human added
    to_negate = proposed - decided      a label the human rejected

Decisions where those are both empty are marked synced without an emit.

isAutomated is FALSE here, unlike the worker's. These are human verdicts, and
Ozone denormalises report.isAutomated from modTool.meta.isAutomated -- reusing
moderate.MOD_TOOL would file reviewed decisions as machine output and make the
mod log unable to tell them apart.

    python ozone_sync.py                 # dry run: shows what it would emit
    python ozone_sync.py --apply         # actually emits
    python ozone_sync.py --apply --limit 20
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

from manifest import default_db  # noqa: E402

# Human review, not model output. See the note above on isAutomated.
SORTER_MOD_TOOL = {
    "name": "xblock-sorter",
    "meta": {"isAutomated": False, "tool": "pipeline/sorter.py"},
}
COMMENT = "reviewed:xblock-sorter"


def migrate(db: sqlite3.Connection) -> None:
    """Add sync_note to tables created before it existed."""
    cols = {r[1] for r in db.execute("PRAGMA table_info(sorter_decisions)")}
    if "sync_note" not in cols:
        db.execute("ALTER TABLE sorter_decisions ADD COLUMN sync_note TEXT")
        db.commit()


def unsyncable(db: sqlite3.Connection) -> list[str]:
    """Decisions that can never reach Ozone, because there is no subject.

    The 'imported' bucket came from the ImageFolder corpus, not the firehose:
    no post, no did, no rkey. Reviewing them is still worth doing -- the
    verdicts are training data -- but a moderation event needs a strongRef to
    something, and there is nothing to point at. Settled explicitly so they do
    not sit in the queue being retried forever.
    """
    return [r[0] for r in db.execute("""
        SELECT d.cid FROM sorter_decisions d
          JOIN images i ON i.cid = d.cid
         WHERE d.synced_at IS NULL
           AND (i.post_uri IS NULL OR i.post_uri = ''
                OR i.did IS NULL OR i.did = ''
                OR i.rkey IS NULL OR i.rkey = '')
    """)]


def pending(db: sqlite3.Connection, limit: int | None) -> list[dict]:
    """Unsynced decisions, joined to the post they belong to."""
    q = """
        SELECT d.cid, d.proposed, d.decided, d.action, d.decided_at, d.applied,
               i.did, i.rkey, i.post_uri, o.record_cid
          FROM sorter_decisions d
          JOIN images i ON i.cid = d.cid
          LEFT JOIN ozone_labels o ON o.cid = d.cid
         WHERE d.synced_at IS NULL
           AND d.action <> 'defer'
           AND i.post_uri IS NOT NULL AND i.post_uri != ''
           AND i.did IS NOT NULL AND i.did != ''
           AND i.rkey IS NOT NULL AND i.rkey != ''
         ORDER BY d.decided_at
    """
    # No LIMIT here on purpose. Limiting the DECISIONS read means a trial run
    # spends its budget on whatever was decided first -- which was 100
    # training-corpus confirmations carrying no labels, so a --limit 20 run
    # emitted nothing at all. The cap belongs on events emitted, applied in
    # run() once it is known which decisions actually need one.
    from label_values import LABEL_VALUES

    out = []
    for r in db.execute(q):
        proposed = set(json.loads(r["proposed"]))
        decided = set(json.loads(r["decided"]))

        # The verdict in published-value space, which is what Ozone speaks.
        want = {LABEL_VALUES[c] for c in decided
                if c in LABEL_VALUES and LABEL_VALUES[c]}

        # What Ozone actually had when the decision was made. Falls back to the
        # classifier's proposal only when the queue importer never recorded it
        # -- diffing on the proposal is wrong for anything appealed, since the
        # model may no longer predict the label being disputed.
        raw = r["applied"] if "applied" in r.keys() else None
        if raw is None:
            have = {LABEL_VALUES[c] for c in proposed
                    if c in LABEL_VALUES and LABEL_VALUES[c]}
            basis = "proposal"
        else:
            have = set(json.loads(raw))
            basis = "ozone"

        out.append({
            "cid": r["cid"], "did": r["did"], "rkey": r["rkey"],
            "uri": r["post_uri"], "basis": basis,
            "record_cid": r["record_cid"] if "record_cid" in r.keys() else None,
            "create": want - have, "negate": have - want,
        })
    return out


def to_values(values: set[str]) -> list[str]:
    """Already published-value space by the time it gets here.

    pending() maps the human's class names through LABEL_VALUES and reads
    Ozone's own values raw, so this only orders and de-duplicates. Mapping
    again here would drop retired values such as newsmedia-screenshot, which
    are still applied to appealed posts and must stay negatable.
    """
    return sorted(dict.fromkeys(values))


def group_by_post(rows: list[dict]) -> dict[str, dict]:
    """One Ozone event per post, not per image: several images in one post can
    carry the same verdict, and emitting per image would duplicate it."""
    posts: dict[str, dict] = {}
    for r in rows:
        p = posts.setdefault(r["uri"], {
            "uri": r["uri"], "did": r["did"], "rkey": r["rkey"],
            "record_cid": None,
            "create": set(), "negate": set(), "blobs": [], "cids": []})
        if r.get("record_cid") and not p["record_cid"]:
            p["record_cid"] = r["record_cid"]
        p["create"] |= r["create"]
        p["negate"] |= r["negate"]
        p["cids"].append(r["cid"])
        if r["create"] or r["negate"]:
            p["blobs"].append(r["cid"])
    return posts


async def resolve_cid(client, did: str, rkey: str) -> str | None:
    """The post record's cid, which strongRef needs and images does not store."""
    try:
        rec = await client.com.atproto.repo.get_record(params={
            "repo": did, "collection": "app.bsky.feed.post", "rkey": rkey})
        return getattr(rec, "cid", None)
    except Exception as e:
        print(f"    ! could not resolve {did}/{rkey}: {type(e).__name__}: {e}")
        return None


async def run(args) -> None:
    db = sqlite3.connect(args.db)
    db.row_factory = sqlite3.Row
    migrate(db)

    deferred = db.execute(
        "SELECT COUNT(*) FROM sorter_decisions "
        "WHERE action = 'defer' AND synced_at IS NULL").fetchone()[0]
    if deferred:
        print(f"{deferred} decisions deferred (marked wrong in a grid that "
              f"proposed no label, so the right label is not yet known)")
        print("  skipped: Ozone is left exactly as it is for these")

    orphans = unsyncable(db)
    if orphans:
        print(f"{len(orphans)} decisions have no Bluesky subject "
              f"(imported corpus images, not from the firehose)")
        if args.apply:
            now_o = datetime.now(timezone.utc).isoformat()
            db.executemany(
                "UPDATE sorter_decisions SET synced_at = ?, sync_note = ? "
                "WHERE cid = ?",
                [(now_o, "no subject: not a firehose post", c) for c in orphans])
            db.commit()
            print("  settled as unsyncable (kept as training data)")
        else:
            print("  would be settled as unsyncable")

    rows = pending(db, args.limit)
    if not rows:
        print("nothing to sync")
        return

    posts = group_by_post(rows)
    changed = {u: p for u, p in posts.items() if p["create"] or p["negate"]}
    noop = {u: p for u, p in posts.items() if not (p["create"] or p["negate"])}

    print(f"{len(rows)} unsynced decisions across {len(posts)} posts")
    print(f"  {len(changed)} posts need an event")
    print(f"  {len(noop)} posts agree with what was already published "
          f"(marked synced, no emit)")

    # Cap the events, not the decisions read.
    if args.limit and len(changed) > args.limit:
        keep = list(changed)[:args.limit]
        print(f"  --limit {args.limit}: emitting the first {len(keep)} of "
              f"{len(changed)}, rest stay queued")
        changed = {u: changed[u] for u in keep}

    for p in list(changed.values())[:args.show]:
        print(f"    {p['uri']}")
        if p["create"]:
            print(f"        create: {to_values(p['create'])}")
        if p["negate"]:
            print(f"        negate: {to_values(p['negate'])}")

    now = datetime.now(timezone.utc).isoformat()

    if not args.apply:
        print("\nDRY RUN -- nothing emitted, nothing marked. Use --apply.")
        return

    import moderate
    await moderate.auth_client()
    client = moderate.client

    # No-ops first: cheap, and it shrinks the retry surface if the emits fail.
    if noop:
        db.executemany("UPDATE sorter_decisions SET synced_at = ? WHERE cid = ?",
                       [(now, c) for p in noop.values() for c in p["cids"]])
        db.commit()
        print(f"marked {sum(len(p['cids']) for p in noop.values())} no-op decisions synced")

    ok = failed = 0
    for i, p in enumerate(changed.values(), 1):
        # Ozone's own record cid, captured at import. Only fall back to the
        # network when it is absent, which happens for a subject that carries
        # no label at all -- and that has nothing to negate anyway.
        post_cid = p.get("record_cid") or await resolve_cid(client, p["did"], p["rkey"])
        if not post_cid:
            failed += 1
            continue

        data = {
            "event": {
                "$type": "tools.ozone.moderation.defs#modEventLabel",
                "createLabelVals": to_values(p["create"]),
                "negateLabelVals": to_values(p["negate"]),
                "comment": COMMENT,
            },
            "subject": {"$type": "com.atproto.repo.strongRef",
                        "uri": p["uri"], "cid": post_cid},
            "createdBy": client._session.did,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "subjectBlobCids": list(dict.fromkeys(p["blobs"])),
            "modTool": SORTER_MOD_TOOL,
        }
        try:
            await client.tools.ozone.moderation.emit_event(data=data)
        except Exception as e:
            if await moderate._reauth_if_needed(e):
                try:
                    await client.tools.ozone.moderation.emit_event(data=data)
                except Exception as e2:
                    print(f"    ! retry failed for {p['uri']}: {e2}")
                    failed += 1
                    continue
            else:
                print(f"    ! emit failed for {p['uri']}: {e}")
                failed += 1
                continue

        # Marked only after the emit succeeded, so a crash re-tries rather than
        # silently dropping the decision.
        db.executemany("UPDATE sorter_decisions SET synced_at = ? WHERE cid = ?",
                       [(now, c) for c in p["cids"]])
        db.commit()
        ok += 1
        print(f"\r  emitted {ok}/{len(changed)} (failed {failed})", end="", flush=True)
        await asyncio.sleep(args.delay)
    print()
    print(f"done: {ok} posts emitted, {failed} failed "
          f"(failures stay unsynced and will retry)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--apply", action="store_true",
                   help="actually emit; without it this is a dry run")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--show", type=int, default=10,
                   help="how many pending posts to print")
    p.add_argument("--delay", type=float, default=0.3,
                   help="seconds between emits, to stay under rate limits")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

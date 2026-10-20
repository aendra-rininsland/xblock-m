#!/usr/bin/env python3
"""Measure Clef against the operator's own sorter decisions.

Every previous measurement was limited the same way: ground truth exists only
for the training corpus, which is ~97% non-screenshots, so the positive cases
that the moderation queue is made of were never really tested. Three runs in a
row reported a classifier baseline of 97-99% and a gate that could not beat it,
which says more about the sample than about either model.

The sorter decisions are the missing data. They are human verdicts on actual
queue images -- reported and appealed posts -- recorded with the model's
proposal beside the call, which is exactly what the corpus could not provide.
They cost nothing and they are the right population.

Three groups, because they ask different questions:

  confirm on an appeal where the classifier proposed nothing
      the operator agreed the post should carry NO label. Clef should also
      see no platform. A high probability here is a false positive on the
      very population that generates complaints.

  defer
      the operator OVERRULED the classifier: it proposed nothing and they
      said this really is a screenshot. The hardest cases in the queue, and
      the direct test of whether Clef catches what the classifier missed.

  reject on a labelled grid
      the operator said the proposed label was wrong.

Two caveats kept in view. The operator's verdicts are not infallible, and a
grid confirmation is a weaker signal than a deliberate mark -- a screen is
accepted wholesale, so an error of omission is easy. And `defer` means "this is
a platform" without saying which, so it can only be scored as
screenshot-or-not.

    python clef_vs_human.py --limit 600
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

from manifest import CLASSES, NEGATIVE, default_db, default_images  # noqa: E402

PLATS = [c for c in CLASSES if c != NEGATIVE]


def decisions(db_path: str, images_root: Path, limit: int, buckets: list[str]):
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    q = """
        SELECT d.cid, d.proposed, d.decided, d.action, d.applied,
               i.path, i.bucket
          FROM sorter_decisions d
          JOIN images i ON i.cid = d.cid
         WHERE d.action IN ('confirm','reject','defer')
    """
    params: list = []
    if buckets:
        q += f" AND i.bucket IN ({','.join('?' * len(buckets))})"
        params = buckets
    q += " ORDER BY d.decided_at LIMIT ?"
    params = [*params, limit]

    out = []
    for r in db.execute(q, params):
        f = images_root / r["path"] if not Path(r["path"]).is_absolute() else Path(r["path"])
        if not f.is_file():
            continue
        out.append({
            "cid": r["cid"], "path": str(f), "bucket": r["bucket"],
            "action": r["action"],
            "proposed": json.loads(r["proposed"]),
            "decided": json.loads(r["decided"]),
            "applied": json.loads(r["applied"] or "[]"),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=default_db())
    ap.add_argument("--images", default=default_images())
    ap.add_argument("--backend", default="clef:clef")
    ap.add_argument("--bucket", nargs="*",
                    default=["ozone-appeal", "ozone-reported"])
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--from", dest="src", default=None)
    ap.add_argument("--out", default="/tmp/clef-vs-human.json")
    args = ap.parse_args()

    if args.src:
        recs = json.load(open(args.src))["records"]
        print(f"re-analysing {len(recs)} saved records (no API calls)")
    else:
        rows = decisions(args.db, Path(args.images), args.limit, args.bucket)
        if not rows:
            sys.exit("no sorter decisions on queue images yet")
        by = collections.Counter(r["action"] for r in rows)
        print(f"{len(rows)} decisions on queue images: {dict(by)}")
        print(f"estimated cost: ${len(rows)*0.00046:.2f}")

        from adjudicate import adjudicate, get_backend
        backend = get_backend(args.backend)
        backend.threshold = 0.0
        recs, t0 = [], time.time()
        for i, r in enumerate(rows, 1):
            try:
                j = adjudicate(backend, r["path"])
                recs.append(dict(r, probs={c.platform: round(c.confidence, 4)
                                           for c in j.platforms}))
            except Exception as e:
                print(f"\n  ! {r['cid'][:16]}: {type(e).__name__}: {str(e)[:60]}")
            el = time.time() - t0
            print(f"\r  {i}/{len(rows)}  eta {(len(rows)-i)*el/i/60:4.1f}m",
                  end="", flush=True)
        print()
        json.dump({"records": recs}, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")

    if not recs:
        sys.exit("nothing scored")

    # The operator said "no platform": confirms in a grid that proposed none.
    cleared = [r for r in recs if r["action"] == "confirm" and not r["proposed"]]
    # The operator overruled the classifier: this IS a screenshot.
    deferred = [r for r in recs if r["action"] == "defer"]
    # The operator confirmed a proposed label.
    kept = [r for r in recs if r["action"] == "confirm" and r["proposed"]]

    print(f"\n=== agreement with the operator, by what they said ===")
    print(f"{'threshold':>10}{'cleared':>22}{'deferred':>22}")
    print(f"{'':>10}{'clef also sees none':>22}{'clef sees a platform':>22}")
    for thr in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        a = sum(1 for r in cleared
                if not any(v >= thr for v in r["probs"].values()))
        b = sum(1 for r in deferred
                if any(v >= thr for v in r["probs"].values()))
        pa = f"{a}/{len(cleared)} = {a/len(cleared):.0%}" if cleared else "-"
        pb = f"{b}/{len(deferred)} = {b/len(deferred):.0%}" if deferred else "-"
        print(f"{thr:>10.2f}{pa:>22}{pb:>22}")

    if kept:
        print(f"\n=== labels the operator CONFIRMED (n={len(kept)}) ===")
        for thr in (0.5, 0.7, 0.9):
            ok = sum(1 for r in kept
                     if {p for p in PLATS if r["probs"].get(p, 0) >= thr}
                     == set(r["decided"]))
            print(f"  thr {thr:.1f}: clef matches exactly {ok}/{len(kept)} "
                  f"= {ok/len(kept):.0%}")

    # The headline question: could Clef have found the deferrals for you?
    if deferred and cleared:
        print(f"\n=== could clef pre-sort the appeals? ===")
        print("  ranking all 'no platform' appeals by clef's top probability,")
        print("  how far down the list are the ones you marked as screenshots?")
        pool = [(max(r["probs"].values(), default=0.0), r["action"])
                for r in cleared + deferred]
        pool.sort(key=lambda kv: -kv[0])
        total_def = len(deferred)
        for frac in (0.1, 0.2, 0.3, 0.5):
            top = pool[:max(1, int(len(pool) * frac))]
            found = sum(1 for _, a in top if a == "defer")
            print(f"    top {frac:.0%} of the list holds {found}/{total_def} "
                  f"= {found/total_def:.0%} of them")


if __name__ == "__main__":
    main()

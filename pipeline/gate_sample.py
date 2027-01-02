#!/usr/bin/env python3
"""A second opinion over a QUEUE-REPRESENTATIVE sample, to size the gate.

calibrate_adjudicator.py caps images per class, which is right for measuring
per-class accuracy -- without it the rare classes would never appear. But it
makes the sample useless for sizing a gate: it over-represents `ngl`, `tumblr`
and `fediverse` by orders of magnitude relative to a real queue where twitter
dominates. The first gate measurement showed the cost of that -- the classifier
scored 54.8% on the balanced sample and 12.5% on the eight hardest rows of it.

This samples held-out images UNIFORMLY AT RANDOM instead, so the class mix is
whatever the labelled corpus actually contains. Coverage and precision measured
here are the numbers the gate would really deliver.

Two speed choices, because this has to run over thousands of images to be
useful and 20s each does not scale:

  * `evidence` is dropped from the schema. It exists so a human can audit one
    decision; the gate only needs the label. It is also most of the output
    tokens, and output tokens are the whole latency.
  * the worker must be paused by the CALLER, not here -- this script does not
    touch production. See cal-paused.sh for the pattern (watchdog first, then
    worker, restored by a trap).

    python gate_sample.py --n 300 --backend ollama:qwen2.5vl:7b
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from adjudicate import PLATFORMS, adjudicate, get_backend  # noqa: E402
from manifest import default_db, default_images  # noqa: E402

# The flat schema minus `evidence`. _to_judgement already defaults it to "".
LEAN_SCHEMA = {
    "type": "object",
    "properties": {
        "platform": {"type": "string", "enum": list(PLATFORMS)},
        "second_platform": {"type": "string", "enum": [*PLATFORMS, "none"]},
        "confidence": {"type": "number"},
    },
    "required": ["platform", "second_platform", "confidence"],
}


def held_out(db_path: str, images_root: Path) -> list[dict]:
    """Held-out, human-labelled images with their truth sets."""
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    rows = db.execute("""
        SELECT i.cid, i.path
          FROM images i
          JOIN splits s ON s.cid = i.cid
         WHERE s.split IN ('val','test')
           AND EXISTS (SELECT 1 FROM labels l
                        WHERE l.cid = i.cid AND l.source = 'human')
         ORDER BY i.cid
    """).fetchall()

    truth: dict[str, set[str]] = {}
    for cid, label in db.execute(
            "SELECT cid, label FROM labels WHERE source = 'human'"):
        if label in PLATFORMS:
            truth.setdefault(cid, set()).add(label)

    out = []
    for r in rows:
        p = images_root / r["path"] if not Path(r["path"]).is_absolute() else Path(r["path"])
        if p.is_file():
            out.append({"cid": r["cid"], "path": p,
                        "truth": sorted(truth.get(r["cid"], set()))})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--images", default=default_images())
    p.add_argument("--backend", default="ollama:qwen2.5vl:7b")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261019)
    p.add_argument("--keep-evidence", action="store_true",
                   help="keep the evidence field (roughly 4x slower)")
    p.add_argument("--out", default="gate-sample.json")
    args = p.parse_args()

    pool = held_out(args.db, Path(args.images))
    if not pool:
        sys.exit("no held-out human-labelled images with files on disk")

    random.Random(args.seed).shuffle(pool)
    sample = pool[:args.n]

    import collections
    hist = collections.Counter(t for r in sample for t in r["truth"]) or {}
    none = sum(1 for r in sample if not r["truth"])
    print(f"pool {len(pool)} held-out images; sampled {len(sample)} uniformly "
          f"(seed {args.seed})")
    print("  class mix of the sample (this is the queue-like distribution):")
    for k, v in hist.most_common():
        print(f"    {k:14} {v:4}  {v/len(sample):5.1%}")
    if none:
        print(f"    {'(no platform)':14} {none:4}  {none/len(sample):5.1%}")

    backend = get_backend(args.backend)
    if not args.keep_evidence and hasattr(backend, "schema"):
        backend.schema = LEAN_SCHEMA
        print("  evidence dropped from the schema (gate needs the label, not prose)")

    records, failures = [], []
    t0 = time.time()
    for i, r in enumerate(sample, 1):
        try:
            j = adjudicate(backend, r["path"])
            records.append({
                "cid": r["cid"],
                "truth_labels": r["truth"],
                "predicted_set": sorted(j.platform_names),
                "confidence": j.top_confidence,
                "nature": j.nature,
            })
        except Exception as e:
            failures.append({"cid": r["cid"], "error": f"{type(e).__name__}: {e}"})

        el = time.time() - t0
        rate = i / el if el else 0
        eta = (len(sample) - i) / rate if rate else 0
        print(f"\r  {i}/{len(sample)}  ok={len(records)} fail={len(failures)}  "
              f"{el/i:4.1f}s/img  eta {eta/60:5.1f}m", end="", flush=True)
    print()

    json.dump({"model": args.backend, "source": "human",
               "sampling": "uniform over held-out (val+test)",
               "seed": args.seed, "scored": len(records),
               "records": records, "failures": failures},
              open(args.out, "w"), indent=2)
    print(f"wrote {args.out}  ({len(records)} scored, {len(failures)} failed, "
          f"{(time.time()-t0)/60:.1f} min)")
    if failures:
        print("  first failures:")
        for f in failures[:3]:
            print(f"    {f['cid'][:18]}  {f['error'][:90]}")


if __name__ == "__main__":
    main()

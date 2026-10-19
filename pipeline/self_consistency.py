#!/usr/bin/env python3
"""Does SAMPLE DISAGREEMENT work as a confidence signal where self-report does not?

Four open models now fail the policy gate the same way. Each emits only two or
three distinct confidence values, and for the dense 12B the gate came out
slightly inverted: every error at 1.0 while some correct answers sat at 0.9.
Accuracy barely moved with scale (64%, 64%, 67%), so the bottleneck is not
parameter count. Asking a mid-size open model to self-report a probability
simply does not produce a calibrated number.

Self-consistency asks a different question. Instead of "how sure are you",
sample the same image N times at non-zero temperature and measure how often the
model lands on the same answer. That signal is not self-reported -- it is
observed from behaviour, so a model that cannot introspect can still produce
it. The hypothesis is that images it gets right are ones it answers the same
way every time, and images it gets wrong are ones it wavers on.

What decides it is the same test every other candidate failed:

    min(consistency when RIGHT)  >  max(consistency when WRONG)

If no threshold separates them the signal is useless, exactly as a flat
self-reported confidence was. Reported alongside is the accuracy of the modal
answer, since majority voting may beat a single greedy sample regardless of
whether the gate works.

Costs N passes per image. The local 7B does ~5s a sample with evidence dropped,
so 5 samples is ~25s an image. Needs the worker paused -- stop xblock-watchdog
FIRST or it restarts the worker within 60s.

    python self_consistency.py --per-class 3 --samples 5
"""
from __future__ import annotations

import argparse
import collections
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

# No evidence field: it is for a human reading one decision, and here it is
# most of the output tokens, which is all of the latency across N samples.
LEAN_SCHEMA = {
    "type": "object",
    "properties": {
        "platform": {"type": "string", "enum": list(PLATFORMS)},
        "second_platform": {"type": "string", "enum": [*PLATFORMS, "none"]},
        "confidence": {"type": "number"},
    },
    "required": ["platform", "second_platform", "confidence"],
}


def ground_truth(db_path: str, images_root: Path, per_class: int, seed: int):
    """A class-capped sample, so rare classes appear and there are enough
    WRONG answers to test a threshold against. A uniform sample of this corpus
    is ~97% negatives and would be almost all easy cases."""
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row

    truth: dict[str, set[str]] = {}
    for cid, label in db.execute(
            "SELECT cid, label FROM labels WHERE source = 'human'"):
        if label in PLATFORMS:
            truth.setdefault(cid, set()).add(label)

    rows = db.execute("""
        SELECT i.cid, i.path FROM images i
          JOIN splits s ON s.cid = i.cid
         WHERE s.split IN ('val','test')
           AND EXISTS (SELECT 1 FROM labels l
                        WHERE l.cid = i.cid AND l.source = 'human')
         ORDER BY i.cid""").fetchall()

    buckets: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        p = images_root / r["path"] if not Path(r["path"]).is_absolute() else Path(r["path"])
        if not p.is_file():
            continue
        t = truth.get(r["cid"], set())
        buckets["negative" if not t else sorted(t)[0]].append(
            {"cid": r["cid"], "path": p, "truth": sorted(t)})

    rng = random.Random(seed)
    out = []
    for k in sorted(buckets):
        rng.shuffle(buckets[k])
        out += buckets[k][:per_class]
    rng.shuffle(out)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--images", default=default_images())
    p.add_argument("--backend", default="ollama:qwen2.5vl:7b")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.8,
                   help="must be > 0 or every sample is identical")
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261019)
    p.add_argument("--out", default="/tmp/self-consistency.json")
    args = p.parse_args()

    if args.temperature <= 0:
        sys.exit("temperature must be > 0; at 0 the samples are identical and "
                 "the disagreement rate is trivially zero")

    sample = ground_truth(args.db, Path(args.images), args.per_class, args.seed)
    if not sample:
        sys.exit("no held-out human-labelled images on disk")
    print(f"{len(sample)} images x {args.samples} samples at temperature "
          f"{args.temperature}")

    backend = get_backend(args.backend)
    if hasattr(backend, "schema"):
        backend.schema = LEAN_SCHEMA

    records, t0 = [], time.time()
    for i, row in enumerate(sample, 1):
        answers, failures = [], 0
        for k in range(args.samples):
            # Seed varies per sample; a fixed seed would collapse the samples
            # back to one answer even at high temperature.
            backend.options_override = {"temperature": args.temperature,
                                        "seed": args.seed + i * 100 + k}
            try:
                j = adjudicate(backend, row["path"])
                answers.append(tuple(sorted(j.platform_names)))
            except Exception:
                failures += 1

        if not answers:
            continue
        counts = collections.Counter(answers)
        modal, n_modal = counts.most_common(1)[0]
        records.append({
            "cid": row["cid"],
            "truth": row["truth"],
            "modal": list(modal),
            "consistency": n_modal / len(answers),
            "distinct": len(counts),
            "samples": len(answers),
            "failures": failures,
            "correct": sorted(modal) == sorted(row["truth"]),
        })
        el = time.time() - t0
        print(f"\r  {i}/{len(sample)}  {el/i:4.1f}s/img  "
              f"eta {(len(sample)-i)*el/i/60:4.1f}m", end="", flush=True)
    print()

    right = [r["consistency"] for r in records if r["correct"]]
    wrong = [r["consistency"] for r in records if not r["correct"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

    print(f"\n=== modal answer (majority vote over {args.samples}) ===")
    print(f"  correct {len(right)}/{len(records)} = {len(right)/len(records):.1%}")

    print("\n=== does consistency separate right from wrong? ===")
    print(f"  mean consistency when RIGHT  {mean(right):.3f}  (n={len(right)})")
    print(f"  mean consistency when WRONG  {mean(wrong):.3f}  (n={len(wrong)})")
    if right and wrong:
        lo, hi = min(right), max(wrong)
        print(f"  lowest when right            {lo:.3f}")
        print(f"  highest when wrong           {hi:.3f}")
        print("  -> a threshold EXISTS; the gate can work" if lo > hi
              else "  -> NO threshold separates them, same as self-reported "
                   "confidence")

    print("\n=== how much did the model waver at all? ===")
    d = collections.Counter(r["distinct"] for r in records)
    for k in sorted(d):
        print(f"  {k} distinct answer(s) across {args.samples} samples: {d[k]} images")
    unan = [r for r in records if r["consistency"] == 1.0]
    if unan:
        acc = sum(1 for r in unan if r["correct"]) / len(unan)
        print(f"  unanimous images: {len(unan)}, of which correct {acc:.1%}")
    split = [r for r in records if r["consistency"] < 1.0]
    if split:
        acc = sum(1 for r in split if r["correct"]) / len(split)
        print(f"  non-unanimous:    {len(split)}, of which correct {acc:.1%}")

    json.dump({"backend": args.backend, "samples": args.samples,
               "temperature": args.temperature, "records": records},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

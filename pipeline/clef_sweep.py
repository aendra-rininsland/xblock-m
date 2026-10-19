#!/usr/bin/env python3
"""Dump Clef's full probability vector per image, then sweep thresholds.

The first calibration run scored 22/33 with a flat 0.5 cut, and `twitter`
appeared in almost every error -- bluesky, discord, instagram, reddit, tumblr
and truthsocial all lost to it. That is the signature of a badly placed
threshold, not of a model that cannot tell them apart.

It also only became a question worth asking with this model. Every VLM tried
emitted two or three distinct confidence values, so there was no threshold to
move: a cut at 0.9 and a cut at 0.99 selected exactly the same images. Clef
returns continuous probabilities, which is the same property that lets the swin
classifier be tuned per class (0.8 for most, 0.46 for discord).

So: fetch the 11 probabilities per image once, then sweep offline. The sweep
costs nothing and can be re-run against the saved vectors.

Fitting a threshold on the same images used to report accuracy would of course
flatter it, so the sweep fits on one half and reports on the other.

    python clef_sweep.py --per-class 4          # fetch, then sweep
    python clef_sweep.py --from /tmp/clef-probs.json   # re-sweep, no API calls
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

from adjudicate import PLATFORMS, get_backend  # noqa: E402
from manifest import default_db, default_images  # noqa: E402

PLATS = [p for p in PLATFORMS if p in (
    "twitter", "bluesky", "threads", "discord", "facebook", "instagram",
    "reddit", "truthsocial", "tumblr", "fediverse", "ngl")]


def sample(db_path: str, images_root: Path, per_class: int, seed: int):
    db = sqlite3.connect(db_path)
    truth: dict[str, set[str]] = {}
    for cid, label in db.execute(
            "SELECT cid, label FROM labels WHERE source = 'human'"):
        if label in PLATS:
            truth.setdefault(cid, set()).add(label)

    rows = db.execute("""
        SELECT i.cid, i.path FROM images i
          JOIN splits s ON s.cid = i.cid
         WHERE s.split IN ('val','test')
           AND EXISTS (SELECT 1 FROM labels l
                        WHERE l.cid = i.cid AND l.source = 'human')
         ORDER BY i.cid""").fetchall()

    buckets = collections.defaultdict(list)
    for cid, p in rows:
        f = images_root / p if not Path(p).is_absolute() else Path(p)
        if not f.is_file():
            continue
        t = sorted(truth.get(cid, set()))
        buckets[t[0] if t else "negative"].append(
            {"cid": cid, "path": str(f), "truth": t})

    rng = random.Random(seed)
    out = []
    for k in sorted(buckets):
        rng.shuffle(buckets[k])
        out += buckets[k][:per_class]
    rng.shuffle(out)
    return out


def fetch(rows, backend) -> list[dict]:
    from adjudicate import adjudicate
    backend.threshold = 0.0            # return every class, not just the firers
    out = []
    for i, r in enumerate(rows, 1):
        try:
            j = adjudicate(backend, r["path"])
        except Exception as e:
            print(f"\n  ! {r['cid'][:16]}: {type(e).__name__}: {e}")
            continue
        out.append({"cid": r["cid"], "truth": r["truth"],
                    "probs": {c.platform: round(c.confidence, 4)
                              for c in j.platforms}})
        print(f"\r  fetched {i}/{len(rows)}", end="", flush=True)
    print()
    return out


def predict(probs: dict, thresholds: dict) -> set[str]:
    return {p for p in PLATS if probs.get(p, 0.0) >= thresholds.get(p, 0.5)}


def accuracy(recs, thresholds) -> float:
    if not recs:
        return float("nan")
    ok = sum(1 for r in recs
             if predict(r["probs"], thresholds) == set(r["truth"]))
    return ok / len(recs)


def tune(recs, grid) -> dict:
    """Greedy per-class fit. Coordinate ascent on exact-set accuracy: each
    class is swept with the others held, which is enough for 11 mostly
    independent thresholds and avoids an 11-dimensional search."""
    thresholds = {p: 0.5 for p in PLATS}
    for _ in range(2):                 # two passes; it converges fast
        for p in PLATS:
            best, best_t = -1.0, thresholds[p]
            for t in grid:
                thresholds[p] = t
                a = accuracy(recs, thresholds)
                if a > best:
                    best, best_t = a, t
            thresholds[p] = best_t
    return thresholds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=default_db())
    ap.add_argument("--images", default=default_images())
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--backend", default="clef:clef")
    ap.add_argument("--from", dest="src", default=None,
                    help="re-sweep saved vectors instead of calling the API")
    ap.add_argument("--out", default="/tmp/clef-probs.json")
    args = ap.parse_args()

    if args.src:
        recs = json.load(open(args.src))["records"]
        print(f"re-sweeping {len(recs)} saved vectors (no API calls)")
    else:
        rows = sample(args.db, Path(args.images), args.per_class, args.seed)
        print(f"fetching {len(rows)} images from clef")
        recs = fetch(rows, get_backend(args.backend))
        json.dump({"records": recs}, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")

    if not recs:
        sys.exit("nothing fetched")

    flat = {p: 0.5 for p in PLATS}
    print(f"\nflat 0.5 threshold:        {accuracy(recs, flat):.1%} "
          f"exact-set over {len(recs)}")

    # Held-out fit: tune on half, report on the other half. Tuning and
    # reporting on the same images would report the fit, not the model.
    rng = random.Random(args.seed)
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    half = len(idx) // 2
    fit = [recs[i] for i in idx[:half]]
    test = [recs[i] for i in idx[half:]]

    grid = [round(x / 20, 2) for x in range(1, 20)]
    tuned = tune(fit, grid)

    print(f"flat 0.5 on the test half: {accuracy(test, flat):.1%} ({len(test)})")
    print(f"tuned     on the test half: {accuracy(test, tuned):.1%}  "
          f"<- fitted on the other {len(fit)}")
    print("\ntuned thresholds:")
    for p in sorted(tuned, key=lambda k: -tuned[k]):
        print(f"  {p:14} {tuned[p]:.2f}")

    # Does the probability separate right from wrong? The question every other
    # candidate failed.
    right, wrong = [], []
    for r in recs:
        pred = predict(r["probs"], tuned)
        conf = max([r["probs"].get(p, 0.0) for p in pred], default=0.0)
        (right if pred == set(r["truth"]) else wrong).append(conf)
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"\nconfidence when right  {mean(right):.3f}  (n={len(right)})")
    print(f"confidence when wrong  {mean(wrong):.3f}  (n={len(wrong)})")
    if right and wrong:
        print(f"  lowest when right    {min(right):.3f}")
        print(f"  highest when wrong   {max(wrong):.3f}")


if __name__ == "__main__":
    main()

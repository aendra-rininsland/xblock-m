#!/usr/bin/env python3
"""Classifier + Clef agreement, measured on a queue-representative sample.

Two things were established separately and are combined here.

Agreement works as a gate when the second opinion is capable: swin and Sonnet
agreeing lifted precision from 54.8% to 95.8% on held-out images, and
disagreement caught 18 of 18 classifier errors. It failed with the local 7B,
which invented platforms for 5 of 10 non-screenshots, so its disagreements were
mostly its own noise.

Clef is the first cheap second opinion whose probabilities are ordered: mean
0.667 when a label is correct against 0.138 when it is not, and a monotonic
reliability curve. Its raw accuracy is unremarkable (top-1 61%), but a gate
does not need the second model to be right more often than the first -- it
needs the two to fail independently and the disagreements to be informative.

Sampling is UNIFORM over scored images rather than class-capped. The earlier
per-class sample over-represented rare labels and made the classifier look far
worse than it is (54.8% balanced against 99.7% on negatives). A gate is sized
by what the queue actually contains, and --bucket restricts that to the real
moderation queue rather than the training corpus.

    python clef_gate.py --n 400 --bucket ozone-reported ozone-appeal
    python clef_gate.py --from /tmp/clef-gate.json     # re-analyse, no cost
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
sys.path.insert(0, str(HERE.parent / "processor"))

from manifest import CLASSES, NEGATIVE, default_db, default_images  # noqa: E402

PLATS = [c for c in CLASSES if c != NEGATIVE]

try:
    from constants import threshold_for
except Exception:                                            # pragma: no cover
    def threshold_for(_label: str) -> float:
        return 0.8


def rows(db_path: str, images_root: Path, buckets: list[str], n: int, seed: int):
    """Scored, human-labelled, held-out images with the classifier's verdict."""
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row

    truth: dict[str, set[str]] = {}
    for cid, label in db.execute(
            "SELECT cid, label FROM labels WHERE source = 'human'"):
        if label in PLATS:
            truth.setdefault(cid, set()).add(label)

    q = """
        SELECT m.image_cid AS cid, m.all_scores, i.path, i.bucket
          FROM model_scores m
          JOIN images i ON i.cid = m.image_cid
          JOIN splits s ON s.cid = m.image_cid
         WHERE s.split IN ('val','test')
           AND EXISTS (SELECT 1 FROM labels l
                        WHERE l.cid = m.image_cid AND l.source = 'human')
    """
    params: list = []
    if buckets:
        q += f" AND i.bucket IN ({','.join('?' * len(buckets))})"
        params = buckets

    out = []
    for r in db.execute(q, params):
        f = images_root / r["path"] if not Path(r["path"]).is_absolute() else Path(r["path"])
        if not f.is_file():
            continue
        scores = json.loads(r["all_scores"])
        out.append({
            "cid": r["cid"], "path": str(f), "bucket": r["bucket"],
            "truth": sorted(truth.get(r["cid"], set())),
            "clf": sorted(p for p in PLATS
                          if scores.get(p, 0.0) >= threshold_for(p)),
        })

    random.Random(seed).shuffle(out)
    return out[:n]


def fetch(sample, backend_spec: str):
    from adjudicate import adjudicate, get_backend
    backend = get_backend(backend_spec)
    backend.threshold = 0.0             # keep every probability
    out, t0 = [], time.time()
    for i, r in enumerate(sample, 1):
        try:
            j = adjudicate(backend, r["path"])
            r = dict(r, probs={c.platform: round(c.confidence, 4)
                               for c in j.platforms})
            out.append(r)
        except Exception as e:
            print(f"\n  ! {r['cid'][:16]}: {type(e).__name__}: {str(e)[:70]}")
        el = time.time() - t0
        print(f"\r  {i}/{len(sample)}  {el/i:4.1f}s/img  "
              f"eta {(len(sample)-i)*el/i/60:4.1f}m", end="", flush=True)
    print()
    return out


def report(recs, thr: float):
    """Coverage and precision of 'the classifier and clef agree'."""
    agree = dis = 0
    agree_ok = dis_clf_ok = dis_clef_ok = 0
    for r in recs:
        clf = set(r["clf"])
        clef = {p for p in PLATS if r["probs"].get(p, 0.0) >= thr}
        t = set(r["truth"])
        if clf == clef:
            agree += 1
            agree_ok += clf == t
        else:
            dis += 1
            dis_clf_ok += clf == t
            dis_clef_ok += clef == t
    n = len(recs)
    base = sum(1 for r in recs if set(r["clf"]) == set(r["truth"])) / n
    return {
        "thr": thr, "n": n, "base": base,
        "coverage": agree / n,
        "precision": (agree_ok / agree) if agree else float("nan"),
        "agree": agree, "agree_ok": agree_ok,
        "dis": dis,
        "dis_clf": (dis_clf_ok / dis) if dis else float("nan"),
        "dis_clef": (dis_clef_ok / dis) if dis else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=default_db())
    ap.add_argument("--images", default=default_images())
    ap.add_argument("--backend", default="clef:clef")
    ap.add_argument("--bucket", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--from", dest="src", default=None)
    ap.add_argument("--out", default="/tmp/clef-gate.json")
    args = ap.parse_args()

    if args.src:
        recs = json.load(open(args.src))["records"]
        print(f"re-analysing {len(recs)} saved records (no API calls)")
    else:
        sample = rows(args.db, Path(args.images), args.bucket, args.n, args.seed)
        if not sample:
            sys.exit("no scored, human-labelled, held-out images for that bucket")
        pos = sum(1 for r in sample if r["truth"])
        print(f"{len(sample)} images ({pos} with a platform, "
              f"{len(sample)-pos} negatives)")
        print(f"estimated cost: ${len(sample)*0.00046:.2f}")
        recs = fetch(sample, args.backend)
        json.dump({"records": recs}, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")

    if not recs:
        sys.exit("nothing scored")

    print(f"\n=== classifier + clef agreement ===")
    print(f"{'clef thr':>9}{'coverage':>10}{'precision':>11}{'lift':>8}"
          f"{'disagreements':>15}{'clf right':>11}{'clef right':>12}")
    for thr in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        s = report(recs, thr)
        print(f"{thr:>9.2f}{s['coverage']:>10.1%}{s['precision']:>11.1%}"
              f"{s['precision']-s['base']:>+8.1%}{s['dis']:>15}"
              f"{s['dis_clf']:>11.1%}{s['dis_clef']:>12.1%}")
    print(f"\nclassifier alone on this sample: {report(recs, 0.5)['base']:.1%}")


if __name__ == "__main__":
    main()

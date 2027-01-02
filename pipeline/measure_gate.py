#!/usr/bin/env python3
"""Does AGREEMENT between two models work as a gate, where confidence does not?

Every calibration run so far measured whether a model's own confidence
separates its right answers from its wrong ones. For every local model it does
not: qwen2.5vl:7b emits 0.95 or 1.00 whether it is right or wrong, so no
threshold exists and a confidence gate is theatre.

Agreement is a different signal. If the swin classifier and an independent
second opinion arrive at the same label set by different routes, that
coincidence is evidence in a way that one model's self-reported certainty is
not. This script measures whether it is evidence enough to act on unattended.

What it reports, per second-opinion model:

    coverage   the share of images where the two models agree -- how much of
               the queue the gate would take off your hands
    precision  of those agreeing images, the share where the agreed label set
               is actually correct -- the chance of auto-applying a wrong label

A gate is only worth having if precision is high AND coverage is large. High
precision over 5% of the queue saves nothing; 70% coverage at 80% precision
mislabels one image in five, unattended.

The baseline to beat is the classifier's own accuracy on the same images. If
agreement does not raise precision above that, the second model is adding
nothing and the gate is pointless.

Held-out images only. The classifier trained on 5031 of the 6299, so scoring it
on those would measure memorisation, not generalisation.

    python measure_gate.py                      # val+test, human truth
    python measure_gate.py --splits test        # stricter: test only
    python measure_gate.py --no-store           # do not write model_scores
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

# The weights live in the processor's own hub cache. Point the hub at it and
# prefer offline, so this scores the DEPLOYED checkpoint and never silently
# downloads a different one.
os.environ.setdefault("HF_HUB_CACHE", str(HERE.parent / "processor" / "models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from manifest import CLASSES, NEGATIVE, default_db, default_images  # noqa: E402

PLATFORMS = [c for c in CLASSES if c != NEGATIVE]


def production_thresholds() -> dict[str, float]:
    """The per-class thresholds the live worker actually applies.

    Measuring against evaluate.py's flat default would describe a system that
    is not the one running.
    """
    try:
        from constants import threshold_for
        return {c: float(threshold_for(c)) for c in CLASSES}
    except Exception as e:                                  # pragma: no cover
        print(f"  ! could not read production thresholds ({e}); using 0.5")
        return {c: 0.5 for c in CLASSES}


def score_split(model, db: str, images: str, split: str, batch_size: int):
    """(cid, probs) for every labelled image in a split.

    evaluate.raw_scores does the same work but discards the cids, and the cid
    is what every join here depends on.
    """
    import numpy as np
    import torch
    from PIL import Image

    # read_rows rather than load_manifest_dataset: the latter wraps these same
    # rows in a datasets.Dataset, and `datasets` is not installed in the
    # production env that holds torch. Reading the paths directly keeps this
    # measurement off the critical path of the live worker's dependencies.
    from dataset import read_rows
    from preprocessing import build_transform

    rows = read_rows(db, Path(images), split=split, sources=["human"])
    if not rows:
        raise ValueError(f"no human-labelled images for split={split!r}")

    tf = build_transform()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        tensors, cids = [], []
        for r in chunk:
            try:
                with Image.open(r["image_path"]) as im:
                    tensors.append(tf(im.convert("RGB")))
                cids.append(r["cid"])
            except Exception as e:
                print(f"\n  ! skipped {r['cid'][:16]}: {e}")
        if not tensors:
            continue
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            probs = model(batch).sigmoid().float().cpu().numpy()
        for cid, p in zip(cids, probs):
            out.append((cid, np.asarray(p, dtype=float)))
        print(f"\r  scored {len(out)}/{len(rows)}", end="", flush=True)
    print()
    return out


def fired(probs, thresholds: dict[str, float]) -> set[str]:
    """The platform labels the live worker would publish for these scores."""
    return {c for c, p in zip(CLASSES, probs)
            if c != NEGATIVE and p >= thresholds[c]}


def parse_pred(value) -> set[str]:
    """A second opinion's label set, however that run happened to store it."""
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        names = list(value)
    else:
        names = str(value).replace("+", ",").split(",")
    out = set()
    for n in names:
        n = n.strip()
        if n and n in PLATFORMS:
            out.add(n)
    return out


def truth_sets(db_path: str, cids: set[str]) -> dict[str, set[str]]:
    db = sqlite3.connect(db_path)
    out: dict[str, set[str]] = {c: set() for c in cids}
    q = db.execute("SELECT cid, label FROM labels WHERE source = 'human'")
    for cid, label in q:
        if cid in out and label in PLATFORMS:
            out[cid].add(label)
    return out


def second_opinions(paths: list[Path]) -> dict[str, dict[str, set[str]]]:
    """{model_name: {cid: predicted_set}} from existing calibration runs."""
    found: dict[str, dict[str, set[str]]] = {}
    for p in paths:
        if not p.exists():
            continue
        d = json.load(open(p))
        name = f"{d.get('model', p.stem)} [{p.name}]"
        recs = d.get("records") or []
        got = {}
        for r in recs:
            cid = r.get("cid")
            if not cid:
                continue
            raw = r.get("predicted_set", r.get("predicted"))
            got[cid] = parse_pred(raw)
        if got:
            found[name] = got
    return found


def primary(s: set[str]) -> str | None:
    """A single label to compare when full sets are too strict to ever match."""
    return sorted(s)[0] if s else None


# How much must two models concur before the gate fires? Exact set equality is
# the strictest reading and may never trigger for a model that emits several
# labels; the looser forms trade precision for coverage, which is the knob
# worth tuning rather than assuming.
MODES = {
    "exact set equality":   lambda a, b: a == b,
    "same primary label":   lambda a, b: primary(a) == primary(b),
    "any label in common":  lambda a, b: bool(a & b) or (not a and not b),
}


def report_modes(label: str, pairs: list[tuple[set, set, set]]) -> dict:
    """Coverage/precision for each agreement definition."""
    n = len(pairs)
    if not n:
        print(f"  {label}: no overlapping held-out images")
        return {}
    base = sum(1 for a, b, t in pairs if a == t) / n
    print(f"  {label}  (n={n}, classifier alone {base:.1%})")
    out = {}
    for name, same in MODES.items():
        ag = [(a, b, t) for a, b, t in pairs if same(a, b)]
        # Credit the gate only when the label it would APPLY is right. Under a
        # loose mode the two sets differ, so score the classifier's set, which
        # is what the pipeline already published.
        ok = sum(1 for a, b, t in ag if a == t)
        cov = len(ag) / n
        prec = ok / len(ag) if ag else float("nan")
        lift = (prec - base) if ag else float("nan")
        print(f"    {name:20} coverage {cov:6.1%} ({len(ag):3}/{n})"
              f"   precision {prec:6.1%}   lift {lift:+.1%}")
        out[name] = {"coverage": cov, "precision": prec,
                     "agreed": len(ag), "agreed_right": ok}
    return out


def report(label: str, pairs: list[tuple[set, set, set]]) -> dict:
    """pairs of (classifier_set, second_set, truth_set) -> gate numbers."""
    n = len(pairs)
    if not n:
        print(f"  {label}: no overlapping held-out images")
        return {}

    agree = [(a, b, t) for a, b, t in pairs if a == b]
    agree_right = [1 for a, b, t in agree if a == t]
    clf_right = [1 for a, b, t in pairs if a == t]
    dis = [(a, b, t) for a, b, t in pairs if a != b]
    dis_clf_right = [1 for a, b, t in dis if a == t]
    dis_second_right = [1 for a, b, t in dis if b == t]

    cov = len(agree) / n
    prec = (sum(agree_right) / len(agree)) if agree else float("nan")
    base = sum(clf_right) / n

    print(f"  {label}")
    print(f"    images compared (held out)      {n}")
    print(f"    classifier alone correct        {base:6.1%}   <- baseline to beat")
    print(f"    COVERAGE  they agree            {cov:6.1%}   ({len(agree)}/{n})")
    print(f"    PRECISION agreed label correct  {prec:6.1%}   "
          f"({sum(agree_right)}/{len(agree)})" if agree else
          "    PRECISION n/a")
    if agree:
        wrong = len(agree) - sum(agree_right)
        print(f"    -> auto-applying these would mislabel {wrong} of {len(agree)} "
              f"({1 - prec:.1%})")
    if dis:
        print(f"    on the {len(dis)} DISAGREEMENTS a human would see:")
        print(f"        classifier was right    {sum(dis_clf_right)/len(dis):6.1%}")
        print(f"        second model was right  {sum(dis_second_right)/len(dis):6.1%}")
    return {"n": n, "coverage": cov, "precision": prec, "baseline": base,
            "agreed": len(agree), "agreed_right": sum(agree_right)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--images", default=default_images())
    p.add_argument("--splits", nargs="+", default=["val", "test"],
                   help="held-out splits only; 'train' would measure memorisation")
    p.add_argument("--hub", default="howdyaendra/swin_s3_base_224-xblockm-timm")
    p.add_argument("--weights", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--no-store", action="store_true",
                   help="skip writing model_scores (it is empty and worth filling)")
    p.add_argument("--out", default="gate.json")
    args = p.parse_args()

    if "train" in args.splits:
        sys.exit("refusing to measure on the train split: the classifier saw "
                 "those 5031 images, so any number from them is memorisation")

    from evaluate import load_model

    thresholds = production_thresholds()
    print(f"production thresholds: "
          f"{ {k: v for k, v in sorted(thresholds.items())} }")

    print(f"loading {args.weights or args.hub}")
    model = load_model(args.weights, args.hub, len(CLASSES))

    scored: list[tuple[str, object]] = []
    for s in args.splits:
        print(f"scoring split={s}")
        try:
            scored += score_split(model, args.db, args.images, s, args.batch_size)
        except ValueError as e:
            print(f"  skipped: {e}")
    if not scored:
        sys.exit("nothing scored")

    clf = {cid: fired(probs, thresholds) for cid, probs in scored}
    print(f"\nclassifier scored {len(clf)} held-out images "
          f"({'+'.join(args.splits)}, human-labelled)")

    if not args.no_store:
        db = sqlite3.connect(args.db)
        now = datetime.now(timezone.utc).isoformat()
        db.executemany(
            "INSERT OR REPLACE INTO model_scores "
            "(image_cid, top_label, top_score, all_scores, scored_at, model) "
            "VALUES (?,?,?,?,?,?)",
            [(cid,
              CLASSES[int(probs.argmax())],
              float(probs.max()),
              json.dumps({c: round(float(v), 5) for c, v in zip(CLASSES, probs)}),
              now,
              args.hub) for cid, probs in scored])
        db.commit()
        print(f"stored {len(scored)} rows in model_scores "
              f"(was empty; now reusable by the triage UI)")

    truth = truth_sets(args.db, set(clf))
    seconds = second_opinions([
        HERE / "calibration-human.json",
        HERE / "calibration-imagefolder.json",
        Path("/tmp/cal-qwen7b.json"),
        Path("/tmp/gate-sample-7b.json"),
    ])

    print("\n=== agreement as a gate ===")
    results = {}
    for name, preds in seconds.items():
        pairs = [(clf[c], preds[c], truth[c]) for c in clf if c in preds]
        results[name] = report(name, pairs)
        print()

    print("=== how strict should 'agreement' be? ===")
    modes = {}
    for name, preds in seconds.items():
        pairs = [(clf[c], preds[c], truth[c]) for c in clf if c in preds]
        modes[name] = report_modes(name, pairs)
        print()

    # A uniform sample of the harvest is ~97% images with no platform at all,
    # which is honest about the firehose but not about the moderation queue --
    # the queue is reports against images that were LABELLED. Negatives and
    # platform calls are different jobs for the gate (one auto-clears, the
    # other auto-applies a label to someone's post), so they are reported
    # apart rather than blended into one flattering average.
    print("=== split by what is actually at stake ===")
    for name, preds in seconds.items():
        pairs = [(clf[c], preds[c], truth[c]) for c in clf if c in preds]
        if not pairs:
            continue
        neg = [(a, b, t) for a, b, t in pairs if not t]
        pos = [(a, b, t) for a, b, t in pairs if t]
        print(f"  {name}  (n={len(pairs)})")
        for sub, lab in ((neg, "truth = no platform (auto-CLEAR)"),
                         (pos, "truth = has a platform (auto-LABEL)")):
            if not sub:
                print(f"    {lab:38} none in sample")
                continue
            ag = [(a, b, t) for a, b, t in sub if a == b]
            ok = sum(1 for a, b, t in ag if a == t)
            base = sum(1 for a, b, t in sub if a == t) / len(sub)
            cov = len(ag) / len(sub)
            prec = (ok / len(ag)) if ag else float('nan')
            print(f"    {lab:38} n={len(sub):4}  classifier {base:6.1%}  "
                  f"coverage {cov:6.1%}  precision {prec:6.1%}")
        print()

    json.dump({"splits": args.splits, "classifier": args.hub,
               "scored": len(clf), "results": results, "modes": modes},
              open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score every image into model_scores, so the sorter has a queue to work on.

Deliberately separate from measure_gate.py. That script refuses the train
split, because measuring a classifier on images it trained on reports
memorisation rather than accuracy. This one has the opposite job: the sorter
reviews whatever is in the corpus, and a human confirming a label does not care
which split an image landed in. Loosening the guard in measure_gate.py would
have made the honest measurement easy to get wrong later.

Scores go in model_scores, which the sorter groups by proposed label and orders
by score. Re-running updates in place (INSERT OR REPLACE), so this is the thing
to run after retraining or after a harvest adds images.

    ~/.pyenv/versions/xblock/bin/python pipeline/score_corpus.py
    ~/.pyenv/versions/xblock/bin/python pipeline/score_corpus.py --only-missing
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

os.environ.setdefault("HF_HUB_CACHE", str(HERE.parent / "processor" / "models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from manifest import CLASSES, default_db, default_images  # noqa: E402


def pending(db: sqlite3.Connection, images_root: Path,
            only_missing: bool) -> list[tuple[str, Path]]:
    """Every image with a file on disk, optionally only the unscored ones.

    Reads the images table directly rather than via dataset.read_rows, which
    requires a label to exist -- the sorter's whole purpose is reviewing images
    whose label is not settled.
    """
    q = "SELECT cid, path FROM images"
    if only_missing:
        q += (" WHERE cid NOT IN (SELECT image_cid FROM model_scores "
              "WHERE all_scores IS NOT NULL)")
    out, missing = [], 0
    for cid, path in db.execute(q):
        p = Path(path)
        if not p.is_absolute():
            p = images_root / path
        if p.is_file():
            out.append((cid, p))
        else:
            missing += 1
    if missing:
        print(f"  {missing} rows skipped: file not on disk")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--images", default=default_images())
    p.add_argument("--hub", default="howdyaendra/swin_s3_base_224-xblockm-timm")
    p.add_argument("--weights", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--only-missing", action="store_true",
                   help="skip images already scored (for incremental harvests)")
    args = p.parse_args()

    import torch
    from PIL import Image

    from evaluate import load_model
    from preprocessing import build_transform

    db = sqlite3.connect(args.db)
    # The sorter creates this table, but scoring may well run first.
    db.execute("""CREATE TABLE IF NOT EXISTS model_scores (
                    image_cid TEXT PRIMARY KEY, top_label TEXT, top_score REAL,
                    all_scores TEXT, scored_at TEXT, model TEXT)""")
    db.commit()

    todo = pending(db, Path(args.images), args.only_missing)
    if not todo:
        print("nothing to score")
        return
    print(f"scoring {len(todo)} images with {args.weights or args.hub}")

    model = load_model(args.weights, args.hub, len(CLASSES))
    tf = build_transform()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print(f"  device: {device}")

    now = datetime.now(timezone.utc).isoformat()
    written = failed = 0
    t0 = time.time()

    for i in range(0, len(todo), args.batch_size):
        chunk = todo[i:i + args.batch_size]
        tensors, cids = [], []
        for cid, path in chunk:
            try:
                with Image.open(path) as im:
                    tensors.append(tf(im.convert("RGB")))
                cids.append(cid)
            except Exception:
                failed += 1          # truncated or non-image file; skip it
        if not tensors:
            continue

        with torch.no_grad():
            probs = model(torch.stack(tensors).to(device)).sigmoid().float().cpu().numpy()

        db.executemany(
            "INSERT OR REPLACE INTO model_scores "
            "(image_cid, top_label, top_score, all_scores, scored_at, model) "
            "VALUES (?,?,?,?,?,?)",
            [(cid,
              CLASSES[int(row.argmax())],
              float(row.max()),
              json.dumps({c: round(float(v), 5) for c, v in zip(CLASSES, row)}),
              now, args.hub)
             for cid, row in zip(cids, probs)])
        db.commit()                  # commit per batch: a crash keeps the work
        written += len(cids)

        el = time.time() - t0
        rate = written / el if el else 0
        print(f"\r  {written}/{len(todo)}  {rate:5.1f} img/s  "
              f"eta {(len(todo)-written)/rate/60 if rate else 0:4.1f}m",
              end="", flush=True)
    print()

    total = db.execute("SELECT COUNT(*) FROM model_scores").fetchone()[0]
    print(f"wrote {written} ({failed} unreadable); model_scores now holds {total}")


if __name__ == "__main__":
    main()

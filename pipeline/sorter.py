#!/usr/bin/env python3
"""Bulk label review: homogeneous grids, one keystroke per screen.

Built on two measured facts rather than on hope:

  * The classifier has a calibrated operating point -- threshold-tuned per
    class to ~0.94-0.95 precision -- and scored 99.7% on held-out negatives.
    Its scores are trustworthy enough to ORDER a queue by.
  * A local VLM second opinion is not. qwen2.5vl:7b invented platforms for 5 of
    10 non-screenshots, so gating on model disagreement would have flooded this
    UI with the 7B's own false positives. There is deliberately no second model
    here.

The throughput comes from grouping, not from clicking faster. Every screen
holds images the classifier assigned the SAME label, ordered by score, so
finding the wrong ones is a visual pop-out task rather than 100 separate
decisions. Enter commits the screen.

Nothing in the hot path touches the network. Decisions land in a local table
immediately; pushing them to Ozone is a separate concern, so Ozone being slow
or down never stalls review.

    ~/.pyenv/versions/xblock/bin/python pipeline/sorter.py
    # then open http://127.0.0.1:8081

Runs on 8081 to stay clear of the dashboard on 8080, and is read-only with
respect to everything the live worker uses.
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "processor"))

from manifest import CLASSES, NEGATIVE, default_db, default_images  # noqa: E402

PLATFORMS = [c for c in CLASSES if c != NEGATIVE]

try:
    from constants import threshold_for
except Exception:                                            # pragma: no cover
    def threshold_for(_label: str) -> float:
        return 0.8

SCHEMA = """
-- One row per reviewed image. `proposed` keeps what the model said next to
-- what the human decided, which is what makes this table training data rather
-- than just an audit log.
CREATE TABLE IF NOT EXISTS sorter_decisions (
    cid        TEXT PRIMARY KEY,
    proposed   TEXT NOT NULL,
    decided    TEXT NOT NULL,
    action     TEXT NOT NULL,       -- confirm | reject
    score      REAL,
    batch_id   TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    synced_at  TEXT,                -- NULL until pushed to Ozone
    sync_note  TEXT,                -- why, when it was settled without an emit
    applied    TEXT                 -- label values Ozone had when decided
);
-- Written by import_queue.py; declared here so the sorter runs against a
-- manifest that has never had the queue imported.
CREATE TABLE IF NOT EXISTS ozone_labels (
    cid        TEXT PRIMARY KEY,
    uri        TEXT NOT NULL,
    vals       TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sorter_batch ON sorter_decisions(batch_id);
CREATE INDEX IF NOT EXISTS sorter_unsynced ON sorter_decisions(synced_at)
    WHERE synced_at IS NULL;
"""


def connect(db_path: str) -> sqlite3.Connection:
    db = sqlite3.connect(db_path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    # Tables created before these columns existed.
    cols = {r[1] for r in db.execute("PRAGMA table_info(sorter_decisions)")}
    for name in ("sync_note", "applied"):
        if name not in cols:
            db.execute(f"ALTER TABLE sorter_decisions ADD COLUMN {name} TEXT")
    db.commit()
    return db


def proposed_for(all_scores: dict) -> tuple[list[str], float]:
    """What the live worker would publish, and the score behind it."""
    fired = [(c, all_scores.get(c, 0.0)) for c in PLATFORMS
             if all_scores.get(c, 0.0) >= threshold_for(c)]
    if not fired:
        return [], float(all_scores.get(NEGATIVE, 0.0))
    fired.sort(key=lambda kv: -kv[1])
    return [c for c, _ in fired], float(fired[0][1])


def group_key(labels: list[str]) -> str:
    """Grids must be visually homogeneous, so the key is the exact label set."""
    return "+".join(labels) if labels else "(no platform)"


def build_app(db_path: str, images_root: Path, thumbs: Path):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    app = FastAPI(title="xblock sorter")
    db = connect(db_path)
    thumbs.mkdir(parents=True, exist_ok=True)

    # Score rows are static for a review session, so the grouping is computed
    # once rather than per request.
    def load_pool() -> dict[str, dict[str, list[dict]]]:
        """{bucket: {group: [items]}}.

        Bucketed because the corpus and the live queue are different jobs.
        ozone-reported and ozone-appeal are what somebody is waiting on;
        random/imported are training images. Mixing them would bury a 4,000
        item queue inside 6,000 images nobody reported.
        """
        pool: dict[str, dict[str, list[dict]]] = {}
        rows = db.execute("""
            SELECT m.image_cid AS cid, m.all_scores, i.path, i.bucket
              FROM model_scores m
              JOIN images i ON i.cid = m.image_cid
        """).fetchall()
        for r in rows:
            try:
                scores = json.loads(r["all_scores"])
            except Exception:
                continue
            labels, score = proposed_for(scores)
            (pool.setdefault(r["bucket"] or "unknown", {})
                 .setdefault(group_key(labels), [])
                 .append({"cid": r["cid"], "path": r["path"],
                          "labels": labels, "score": round(score, 4)}))
        for b in pool:
            for k in pool[b]:
                pool[b][k].sort(key=lambda d: -d["score"])
        return pool

    POOL = load_pool()
    PATHS = {d["cid"]: d["path"]
             for groups_ in POOL.values() for v in groups_.values() for d in v}

    # Queue first: these are subjects somebody reported or appealed and is
    # waiting on. The training buckets come after.
    BUCKET_ORDER = ["ozone-appeal", "ozone-reported", "random", "imported"]

    def bucket_rank(b: str) -> int:
        return BUCKET_ORDER.index(b) if b in BUCKET_ORDER else len(BUCKET_ORDER)

    def decided() -> set[str]:
        return {r[0] for r in db.execute("SELECT cid FROM sorter_decisions")}

    @app.get("/api/buckets")
    async def buckets():
        done = decided()
        out = []
        for b, groups_ in POOL.items():
            left = sum(1 for v in groups_.values()
                       for d in v if d["cid"] not in done)
            total = sum(len(v) for v in groups_.values())
            out.append({"bucket": b, "remaining": left, "total": total,
                        "is_queue": b.startswith("ozone-")})
        out.sort(key=lambda x: (bucket_rank(x["bucket"]), -x["remaining"]))
        return {"buckets": out}

    @app.get("/api/groups")
    async def groups(bucket: str | None = None):
        done = decided()
        scope = POOL.get(bucket, {}) if bucket else {
            k: v for g in POOL.values() for k, v in g.items()}
        if bucket and bucket not in POOL:
            raise HTTPException(404, f"no such bucket: {bucket!r}")
        out = []
        for k, items in scope.items():
            left = [d for d in items if d["cid"] not in done]
            if left:
                out.append({"group": k, "remaining": len(left),
                            "top_score": left[0]["score"],
                            "labels": left[0]["labels"]})
        # Biggest groups first: that is where the bulk confirmations are.
        out.sort(key=lambda g: -g["remaining"])
        total = sum(len(v) for v in scope.values())
        done_here = total - sum(g["remaining"] for g in out)
        return {"bucket": bucket, "groups": out, "total": total,
                "decided": done_here, "remaining": total - done_here}

    @app.get("/api/batch")
    async def batch(group: str, bucket: str | None = None, size: int = 100):
        if bucket:
            items = POOL.get(bucket, {}).get(group)
        else:
            items = [d for g in POOL.values() for d in g.get(group, [])]
            items = sorted(items, key=lambda d: -d["score"]) or None
        if items is None:
            raise HTTPException(404, f"no such group: {group!r}")
        done = decided()
        left = [d for d in items if d["cid"] not in done][:size]
        return {"group": group, "bucket": bucket,
                "batch_id": uuid.uuid4().hex[:12],
                "labels": left[0]["labels"] if left else [],
                "items": left}

    @app.get("/thumb/{cid}")
    async def thumb(cid: str):
        """Cached 360px JPEG. Grids of 100 originals would be ~10 MB a screen."""
        if cid not in PATHS:
            raise HTTPException(404, "unknown cid")
        cached = thumbs / f"{cid}.jpg"
        if not cached.exists():
            from PIL import Image
            src = Path(PATHS[cid])
            if not src.is_absolute():
                src = images_root / PATHS[cid]
            if not src.is_file():
                raise HTTPException(404, "image missing on disk")
            try:
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    im.thumbnail((360, 360))
                    buf = io.BytesIO()
                    im.save(buf, "JPEG", quality=82)
                cached.write_bytes(buf.getvalue())
            except Exception as e:
                raise HTTPException(500, f"thumbnail failed: {e}")
        return Response(cached.read_bytes(), media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/image/{cid}")
    async def full_image(cid: str):
        """The original, for the zoom modal.

        Served straight from disk rather than through the thumbnail cache: the
        whole point of zooming is to read text the 360px tile loses.
        """
        if cid not in PATHS:
            raise HTTPException(404, "unknown cid")
        src = Path(PATHS[cid])
        if not src.is_absolute():
            src = images_root / PATHS[cid]
        if not src.is_file():
            raise HTTPException(404, "image missing on disk")
        kind = {".png": "image/png", ".gif": "image/gif",
                ".webp": "image/webp"}.get(src.suffix.lower(), "image/jpeg")
        return Response(src.read_bytes(), media_type=kind,
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.post("/api/commit")
    async def commit(payload: dict):
        """Confirm a screen. `exceptions` are the tiles marked wrong.

        Written in ONE transaction: a half-committed screen would be worse than
        a rejected one, because the operator has already moved on.
        """
        batch_id = payload.get("batch_id") or uuid.uuid4().hex[:12]
        labels = payload.get("labels") or []
        cids = payload.get("cids") or []
        exceptions = set(payload.get("exceptions") or [])
        now = datetime.now(timezone.utc).isoformat()

        scores = {d["cid"]: d["score"]
                  for g in POOL.values() for v in g.values() for d in v}

        # Snapshot what Ozone had at the moment of the decision. The sync diffs
        # against THIS, not against the classifier's proposal: an appealed post
        # whose label the model no longer predicts has proposed == [], so
        # diffing on proposed would emit nothing and clear no appeal.
        applied = dict(db.execute(
            "SELECT cid, vals FROM ozone_labels WHERE cid IN (%s)"
            % ",".join("?" * len(cids)), cids)) if cids else {}

        rows = []
        for cid in cids:
            is_exc = cid in exceptions
            if not is_exc:
                # Accept the proposal. In a "(no platform)" grid that means no
                # label, which is how an appeal gets upheld.
                decided, action = labels, "confirm"
            elif labels:
                # "This is not a <label>." Drop it.
                decided, action = [], "reject"
            else:
                # Marked wrong in a grid proposing NOTHING: the operator is
                # saying this one DOES belong to a platform, but the grid gives
                # them no way to say which. Park it -- the sync skips action
                # 'defer' entirely and leaves Ozone untouched.
                #
                # decided stays in model-class space like every other row.
                # Putting the applied VALUES here instead would be a quiet type
                # error: the sync maps decided through LABEL_VALUES, values map
                # to nothing, and the negation would fire anyway -- clearing the
                # very label the operator just said was correct.
                decided, action = [], "defer"

            rows.append((cid, json.dumps(labels), json.dumps(decided), action,
                         scores.get(cid), batch_id, now, None,
                         applied.get(cid)))
        try:
            db.executemany(
                "INSERT OR REPLACE INTO sorter_decisions "
                "(cid, proposed, decided, action, score, batch_id, decided_at, "
                " synced_at, applied) "
                "VALUES (?,?,?,?,?,?,?,?,?)", rows)
            db.commit()
        except Exception as e:
            db.rollback()
            raise HTTPException(500, f"commit failed, nothing written: {e}")
        return {"batch_id": batch_id, "committed": len(rows),
                "confirmed": len(rows) - len(exceptions),
                "rejected": len(exceptions)}

    @app.post("/api/undo")
    async def undo(payload: dict):
        """Drop a whole batch. Speed is only safe if undo is free."""
        batch_id = payload.get("batch_id")
        if not batch_id:
            raise HTTPException(400, "batch_id required")
        cur = db.execute("DELETE FROM sorter_decisions WHERE batch_id = ?",
                         (batch_id,))
        db.commit()
        return {"batch_id": batch_id, "undone": cur.rowcount}

    # --- relabel pass ------------------------------------------------------
    # Grids can only say "the proposal is wrong", never what the right answer
    # is. Items marked in a grid proposing nothing land here as 'defer', and
    # this is the only place a label can be ADDED rather than removed -- so it
    # is also the only path that makes the sync's create side non-empty.

    @app.get("/api/relabel/queue")
    async def relabel_queue(size: int = 50):
        rows = db.execute("""
            SELECT d.cid, d.proposed, d.score, i.bucket, o.vals
              FROM sorter_decisions d
              JOIN images i ON i.cid = d.cid
              LEFT JOIN ozone_labels o ON o.cid = d.cid
             WHERE d.action = 'defer'
             ORDER BY d.decided_at
             LIMIT ?""", (size,)).fetchall()
        return {"classes": PLATFORMS,
                "items": [{"cid": r["cid"],
                           "bucket": r["bucket"],
                           "score": r["score"],
                           "applied": json.loads(r["vals"] or "[]")}
                          for r in rows],
                "remaining": db.execute(
                    "SELECT COUNT(*) FROM sorter_decisions "
                    "WHERE action = 'defer'").fetchone()[0]}

    @app.post("/api/relabel/commit")
    async def relabel_commit(payload: dict):
        cid = payload.get("cid")
        labels = [c for c in (payload.get("labels") or []) if c in PLATFORMS]
        batch_id = payload.get("batch_id") or uuid.uuid4().hex[:12]
        if not cid:
            raise HTTPException(400, "cid required")
        now = datetime.now(timezone.utc).isoformat()
        try:
            db.execute(
                "UPDATE sorter_decisions SET decided = ?, action = 'relabel', "
                "batch_id = ?, decided_at = ? WHERE cid = ?",
                (json.dumps(sorted(labels)), batch_id, now, cid))
            db.commit()
        except Exception as e:
            db.rollback()
            raise HTTPException(500, f"relabel failed: {e}")
        return {"cid": cid, "labels": sorted(labels), "batch_id": batch_id}

    @app.post("/api/relabel/undo")
    async def relabel_undo(payload: dict):
        """Back to 'defer', not deleted -- the grid decision that produced it
        is still valid and should not have to be made again."""
        cid = payload.get("cid")
        if not cid:
            raise HTTPException(400, "cid required")
        db.execute("UPDATE sorter_decisions SET decided = '[]', "
                   "action = 'defer' WHERE cid = ?", (cid,))
        db.commit()
        return {"cid": cid, "restored": "defer"}

    @app.get("/relabel")
    async def relabel_page():
        return HTMLResponse(RELABEL_HTML)

    @app.get("/api/stats")
    async def stats():
        row = db.execute("""
            SELECT COUNT(*) AS n,
                   SUM(action = 'confirm') AS confirmed,
                   SUM(action = 'reject')  AS rejected,
                   SUM(synced_at IS NULL)  AS unsynced
              FROM sorter_decisions""").fetchone()
        total = sum(len(v) for g in POOL.values() for v in g.values())
        return {"total": total, "decided": row["n"] or 0,
                "confirmed": row["confirmed"] or 0,
                "rejected": row["rejected"] or 0,
                "unsynced": row["unsynced"] or 0,
                "remaining": total - (row["n"] or 0)}

    @app.get("/api/export")
    async def export():
        """Decisions as training data: what the model said vs what you said."""
        rows = [dict(r) for r in db.execute(
            "SELECT cid, proposed, decided, action, score, decided_at "
            "FROM sorter_decisions ORDER BY decided_at")]
        for r in rows:
            r["proposed"] = json.loads(r["proposed"])
            r["decided"] = json.loads(r["decided"])
        return JSONResponse(rows)

    @app.get("/")
    async def index():
        return HTMLResponse(HTML)

    return app


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xblock sorter</title>
<style>
  :root {
    --bg: #11131a; --panel: #1a1d27; --line: #2c3040; --fg: #e8eaf0;
    --dim: #9aa0b4; --ok: #3ddc84; --bad: #ff5a5a; --accent: #7aa2ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 14px/1.4 ui-sans-serif, system-ui, -apple-system, sans-serif; }
  header { position: sticky; top: 0; z-index: 10; background: var(--panel);
           border-bottom: 1px solid var(--line); padding: 10px 14px;
           display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  .pill { background: #232735; border: 1px solid var(--line); border-radius: 999px;
          padding: 3px 10px; color: var(--dim); font-variant-numeric: tabular-nums; }
  .pill b { color: var(--fg); }
  h1 { font-size: 15px; margin: 0; font-weight: 650; letter-spacing: .2px; }
  select, button { background: #232735; color: var(--fg); border: 1px solid var(--line);
                   border-radius: 7px; padding: 6px 10px; font: inherit; cursor: pointer; }
  button:hover, select:hover { border-color: var(--accent); }
  #grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
          gap: 6px; padding: 10px; }
  .tile { position: relative; aspect-ratio: 1; background: #0c0e13; border: 2px solid transparent;
          border-radius: 8px; overflow: hidden; cursor: pointer; }
  .tile img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .tile .sc { position: absolute; bottom: 0; left: 0; right: 0; font-size: 10px;
              background: #000a; color: var(--dim); padding: 1px 4px;
              font-variant-numeric: tabular-nums; }
  .tile.marked { border-color: var(--bad); }
  .tile.marked::after { content: "✕"; position: absolute; inset: 0; display: grid;
                        place-items: center; font-size: 36px; color: var(--bad);
                        background: #ff5a5a22; font-weight: 700; }
  .tile.cursor { outline: 3px solid var(--accent); outline-offset: -3px; }
  /* Zoom modal. The thumbnail is 360px and some screenshots are only legible
     at full size, so the grid alone cannot settle every tile. */
  #zoom { position: fixed; inset: 0; z-index: 50; display: none;
          background: #000d; place-items: center; }
  #zoom.open { display: grid; }
  #zoom img { max-width: 94vw; max-height: 88vh; object-fit: contain;
              border-radius: 8px; box-shadow: 0 10px 50px #000; }
  #zoom .meta { position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
                background: var(--panel); border: 1px solid var(--line);
                border-radius: 999px; padding: 5px 14px; color: var(--dim);
                font-variant-numeric: tabular-nums; }
  #zoom .meta b { color: var(--fg); }
  #zoom .meta .mk { color: var(--bad); }
  footer { position: sticky; bottom: 0; background: var(--panel);
           border-top: 1px solid var(--line); padding: 8px 14px; color: var(--dim);
           display: flex; gap: 14px; flex-wrap: wrap; align-items: center; }
  kbd { background: #2b3040; border: 1px solid var(--line); border-bottom-width: 2px;
        border-radius: 5px; padding: 1px 6px; color: var(--fg); font-size: 12px; }
  #msg { color: var(--ok); }
  #empty { padding: 40px 14px; color: var(--dim); }
</style>
</head>
<body>
<header>
  <h1>xblock sorter</h1>
  <select id="bucket" title="which queue"></select>
  <select id="group"></select>
  <span class="pill">screen <b id="n">0</b></span>
  <span class="pill">marked <b id="marked">0</b></span>
  <span class="pill">done <b id="done">0</b> / <b id="total">0</b></span>
  <span class="pill"><b id="rate">0</b>/hr</span>
  <span id="msg"></span>
</header>

<div id="grid"></div>
<div id="empty" hidden>Nothing left in this group. Pick another above.</div>

<div id="zoom">
  <div class="meta"><b id="zscore"></b> <span id="zmark"></span> &nbsp;right-click or <kbd>Esc</kbd> to close</div>
  <img id="zimg" alt="">
</div>

<footer>
  <span><kbd>Enter</kbd> commit screen</span>
  <span><kbd>click</kbd>/<kbd>Space</kbd> mark wrong</span>
  <span><kbd>←→↑↓</kbd> move</span>
  <span><kbd>A</kbd> mark all</span>
  <span><kbd>D</kbd> clear marks</span>
  <span><kbd>Z</kbd> undo last screen</span>
  <span><kbd>N</kbd> skip screen</span>
  <span><kbd>right-click</kbd> zoom / unzoom</span>
</footer>

<script>
const $ = s => document.querySelector(s);
let state = { group: null, batch: null, items: [], marked: new Set(),
              cursor: 0, lastBatch: null, cols: 1, zoom: null,
              sessionStart: Date.now(), sessionCount: 0 };

function say(t, bad) {
  const m = $('#msg'); m.textContent = t;
  m.style.color = bad ? 'var(--bad)' : 'var(--ok)';
  clearTimeout(say._t); say._t = setTimeout(() => m.textContent = '', 2600);
}

async function loadBuckets() {
  const r = await fetch('/api/buckets').then(r => r.json());
  const sel = $('#bucket');
  const keep = state.bucket;
  sel.innerHTML = '';
  for (const b of r.buckets) {
    const o = document.createElement('option');
    o.value = b.bucket;
    // Mark the live queue, so it is obvious which of these someone is waiting on.
    o.textContent = `${b.is_queue ? '● ' : ''}${b.bucket}  (${b.remaining})`;
    sel.appendChild(o);
  }
  if (!r.buckets.length) return;
  state.bucket = (keep && r.buckets.some(b => b.bucket === keep))
                 ? keep : r.buckets[0].bucket;
  sel.value = state.bucket;
}

async function loadGroups() {
  const r = await fetch('/api/groups?bucket=' + encodeURIComponent(state.bucket || ''))
                  .then(r => r.json());
  const sel = $('#group');
  const keep = state.group;
  sel.innerHTML = '';
  for (const g of r.groups) {
    const o = document.createElement('option');
    o.value = g.group;
    o.textContent = `${g.group}  (${g.remaining})`;
    sel.appendChild(o);
  }
  $('#total').textContent = r.total;
  $('#done').textContent = r.decided;
  if (!r.groups.length) { $('#grid').innerHTML = ''; $('#empty').hidden = false; return; }
  $('#empty').hidden = true;
  state.group = (keep && r.groups.some(g => g.group === keep)) ? keep : r.groups[0].group;
  sel.value = state.group;
}

async function loadBatch() {
  if (!state.group) return;
  const r = await fetch(`/api/batch?group=${encodeURIComponent(state.group)}`
                      + `&bucket=${encodeURIComponent(state.bucket || '')}&size=100`)
                  .then(r => r.json());
  state.batch = r.batch_id; state.items = r.items;
  state.marked = new Set(); state.cursor = 0;
  render();
  if (!r.items.length) { await loadGroups(); if (state.items.length === 0) await loadBatch(); }
}

function render() {
  const g = $('#grid');
  g.innerHTML = '';
  state.items.forEach((it, i) => {
    const d = document.createElement('div');
    d.className = 'tile' + (state.marked.has(it.cid) ? ' marked' : '')
                          + (i === state.cursor ? ' cursor' : '');
    // Eager for the first screenful, lazy after: the next rows load while the
    // operator is still scanning the first, so there is never a visible wait.
    d.innerHTML = `<img src="/thumb/${it.cid}" loading="${i < 24 ? 'eager' : 'lazy'}"
                        decoding="async" alt="">
                   <span class="sc">${it.score.toFixed(3)}</span>`;
    d.onclick = () => { toggle(i); };
    // Right-click zooms, and right-clicking again closes it. preventDefault
    // stops the browser context menu, which would otherwise cover the image.
    d.oncontextmenu = e => { e.preventDefault(); toggleZoom(i); };
    g.appendChild(d);
  });
  $('#n').textContent = state.items.length;
  $('#marked').textContent = state.marked.size;
  const el = Math.max(1, (Date.now() - state.sessionStart) / 3600000);
  $('#rate').textContent = Math.round(state.sessionCount / el);
  // Column count drives the up/down arrows.
  const first = g.querySelector('.tile');
  if (first) state.cols = Math.max(1, Math.round(g.clientWidth / first.offsetWidth));
}

function toggle(i) {
  const it = state.items[i]; if (!it) return;
  state.marked.has(it.cid) ? state.marked.delete(it.cid) : state.marked.add(it.cid);
  state.cursor = i;
  render();
  if (state.zoom !== null) paintZoom();   // keep the modal's badge honest
}

function paintZoom() {
  const it = state.items[state.zoom]; if (!it) return;
  $('#zscore').textContent = it.score.toFixed(3);
  $('#zmark').innerHTML = state.marked.has(it.cid)
    ? '<span class="mk">marked wrong</span>' : '';
}

function toggleZoom(i) {
  // Second right-click closes, whether or not it was the same tile.
  if (state.zoom !== null) { closeZoom(); return; }
  const it = state.items[i]; if (!it) return;
  state.zoom = i;
  state.cursor = i;
  $('#zimg').src = `/image/${it.cid}`;
  $('#zoom').classList.add('open');
  paintZoom();
  render();
}

function closeZoom() {
  state.zoom = null;
  $('#zoom').classList.remove('open');
  $('#zimg').removeAttribute('src');   // stop a large decode we no longer need
}

function moveCursor(d) {
  if (!state.items.length) return;
  state.cursor = Math.max(0, Math.min(state.items.length - 1, state.cursor + d));
  render();
  document.querySelectorAll('.tile')[state.cursor]
          ?.scrollIntoView({ block: 'nearest' });
}

async function commit() {
  if (!state.items.length) return;
  const body = { batch_id: state.batch, labels: state.items[0].labels,
                 cids: state.items.map(i => i.cid), exceptions: [...state.marked] };
  const r = await fetch('/api/commit', { method: 'POST',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) { say('commit failed — nothing written', true); return; }
  const j = await r.json();
  state.lastBatch = j.batch_id;
  state.sessionCount += j.committed;
  say(`${j.confirmed} confirmed, ${j.rejected} rejected — Z to undo`);
  await loadBuckets();     // remaining counts move when a screen commits
  await loadGroups();
  await loadBatch();
}

async function undo() {
  if (!state.lastBatch) { say('nothing to undo', true); return; }
  const r = await fetch('/api/undo', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_id: state.lastBatch }) }).then(r => r.json());
  state.sessionCount = Math.max(0, state.sessionCount - r.undone);
  say(`undid ${r.undone}`);
  state.lastBatch = null;
  await loadBuckets();     // remaining counts move when a screen commits
  await loadGroups();
  await loadBatch();
}

addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();

  // While zoomed, only close and mark are live. Enter is deliberately inert:
  // committing a screen you cannot see would be the one unrecoverable-feeling
  // mistake in an interface built for speed.
  if (state.zoom !== null) {
    e.preventDefault();
    if (e.key === 'Escape') closeZoom();
    else if (e.key === ' ') toggle(state.zoom);
    return;
  }

  if (e.key === 'Enter') { e.preventDefault(); commit(); }
  else if (e.key === ' ') { e.preventDefault(); toggle(state.cursor); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); moveCursor(1); }
  else if (e.key === 'ArrowLeft')  { e.preventDefault(); moveCursor(-1); }
  else if (e.key === 'ArrowDown')  { e.preventDefault(); moveCursor(state.cols); }
  else if (e.key === 'ArrowUp')    { e.preventDefault(); moveCursor(-state.cols); }
  else if (k === 'a') { state.items.forEach(i => state.marked.add(i.cid)); render(); }
  else if (k === 'd') { state.marked.clear(); render(); }
  else if (k === 'z') { undo(); }
  else if (k === 'n') { loadBatch(); }
});

$('#group').onchange = e => { state.group = e.target.value; loadBatch(); };
$('#bucket').onchange = async e => {
  state.bucket = e.target.value;
  state.group = null;              // groups differ per bucket
  await loadBuckets();     // remaining counts move when a screen commits
  await loadGroups();
  await loadBatch();
};
addEventListener('resize', render);

// The modal covers the grid, so the second right-click lands here rather than
// on the tile. Left-click anywhere outside the image closes too.
$('#zoom').oncontextmenu = e => { e.preventDefault(); closeZoom(); };
$('#zoom').onclick = e => { if (e.target.id === 'zoom') closeZoom(); };

(async () => { await loadBuckets(); await loadGroups(); await loadBatch(); })();
</script>
</body>
</html>
"""


RELABEL_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xblock relabel</title>
<style>
  :root { --bg:#11131a; --panel:#1a1d27; --line:#2c3040; --fg:#e8eaf0;
          --dim:#9aa0b4; --ok:#3ddc84; --bad:#ff5a5a; --accent:#7aa2ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); height:100vh;
         display:flex; flex-direction:column;
         font:14px/1.4 ui-sans-serif, system-ui, -apple-system, sans-serif; }
  header { background:var(--panel); border-bottom:1px solid var(--line);
           padding:10px 14px; display:flex; gap:14px; align-items:center; }
  h1 { font-size:15px; margin:0; font-weight:650; }
  a { color:var(--accent); }
  .pill { background:#232735; border:1px solid var(--line); border-radius:999px;
          padding:3px 10px; color:var(--dim); font-variant-numeric:tabular-nums; }
  .pill b { color:var(--fg); }
  main { flex:1; display:grid; grid-template-columns:1fr 290px; min-height:0; }
  #stage { display:grid; place-items:center; padding:12px; min-height:0; }
  #stage img { max-width:100%; max-height:100%; object-fit:contain;
               border-radius:8px; }
  aside { border-left:1px solid var(--line); padding:12px; overflow:auto; }
  .lab { display:flex; align-items:center; gap:8px; padding:6px 8px;
         border:1px solid var(--line); border-radius:8px; margin-bottom:5px;
         cursor:pointer; }
  .lab.on { border-color:var(--ok); background:#3ddc8422; }
  .lab kbd { background:#2b3040; border:1px solid var(--line);
             border-bottom-width:2px; border-radius:5px; padding:0 6px; }
  .note { color:var(--dim); margin:10px 0 6px; }
  .cur { color:var(--bad); font-weight:600; }
  footer { background:var(--panel); border-top:1px solid var(--line);
           padding:8px 14px; color:var(--dim); display:flex; gap:14px;
           flex-wrap:wrap; }
  kbd { background:#2b3040; border:1px solid var(--line); border-bottom-width:2px;
        border-radius:5px; padding:1px 6px; color:var(--fg); font-size:12px; }
  #msg { color:var(--ok); }
  #done { padding:40px; color:var(--dim); }
</style>
</head>
<body>
<header>
  <h1>xblock relabel</h1>
  <span class="pill">left <b id="left">0</b></span>
  <span class="pill" id="bucket">—</span>
  <span id="msg"></span>
  <a href="/">back to grids</a>
</header>

<main>
  <div id="stage"><img id="img" alt=""></div>
  <aside>
    <div class="note">Ozone currently has</div>
    <div id="applied" class="cur">—</div>
    <div class="note">set the correct labels</div>
    <div id="labels"></div>
  </aside>
</main>
<div id="done" hidden>Nothing deferred. <a href="/">Back to the grids.</a></div>

<footer>
  <span><kbd>1</kbd>–<kbd>9</kbd><kbd>0</kbd><kbd>-</kbd> toggle label</span>
  <span><kbd>Enter</kbd> save &amp; next</span>
  <span><kbd>X</kbd> no platform</span>
  <span><kbd>S</kbd> skip</span>
  <span><kbd>Z</kbd> undo last</span>
</footer>

<script>
const $ = s => document.querySelector(s);
// Digits rather than mnemonics: 11 classes have too many first-letter
// collisions (threads/truthsocial/tumblr) to be safe at speed.
const KEYS = ['1','2','3','4','5','6','7','8','9','0','-'];
let st = { items: [], i: 0, chosen: new Set(), classes: [], last: null };

function say(t, bad) {
  const m = $('#msg'); m.textContent = t;
  m.style.color = bad ? 'var(--bad)' : 'var(--ok)';
  clearTimeout(say._t); say._t = setTimeout(() => m.textContent = '', 2500);
}

async function load() {
  const r = await fetch('/api/relabel/queue?size=50').then(r => r.json());
  st.items = r.items; st.classes = r.classes; st.i = 0;
  $('#left').textContent = r.remaining;
  if (!r.items.length) { $('#done').hidden = false; document.querySelector('main').hidden = true; return; }
  paintLabels(); show();
}

function paintLabels() {
  const box = $('#labels'); box.innerHTML = '';
  st.classes.forEach((c, i) => {
    const d = document.createElement('div');
    d.className = 'lab'; d.dataset.cls = c;
    d.innerHTML = `<kbd>${KEYS[i] ?? '·'}</kbd><span>${c}</span>`;
    d.onclick = () => toggle(c);
    box.appendChild(d);
  });
}

function show() {
  const it = st.items[st.i];
  if (!it) { load(); return; }
  st.chosen = new Set();
  $('#img').src = `/image/${it.cid}`;
  $('#applied').textContent = it.applied.length ? it.applied.join(', ') : '(none)';
  $('#bucket').textContent = it.bucket;
  paintChosen();
}

function paintChosen() {
  document.querySelectorAll('.lab').forEach(d =>
    d.classList.toggle('on', st.chosen.has(d.dataset.cls)));
}

function toggle(c) {
  // Multi-label on purpose: the classifier head is sigmoid, and a screenshot
  // genuinely can be two platforms (a tweet quoted inside a Bluesky post).
  st.chosen.has(c) ? st.chosen.delete(c) : st.chosen.add(c);
  paintChosen();
}

async function save() {
  const it = st.items[st.i]; if (!it) return;
  const r = await fetch('/api/relabel/commit', { method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ cid: it.cid, labels: [...st.chosen] })
    }).then(r => r.json());
  st.last = it.cid;
  say([...st.chosen].join(', ') || 'no platform');
  st.i++;
  $('#left').textContent = Math.max(0, (+$('#left').textContent) - 1);
  show();
}

async function undo() {
  if (!st.last) { say('nothing to undo', true); return; }
  await fetch('/api/relabel/undo', { method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ cid: st.last }) });
  say('restored to deferred');
  st.last = null;
  st.i = Math.max(0, st.i - 1);
  $('#left').textContent = (+$('#left').textContent) + 1;
  show();
}

addEventListener('keydown', e => {
  const k = e.key.toLowerCase();
  const idx = KEYS.indexOf(e.key);
  if (idx >= 0 && st.classes[idx]) { e.preventDefault(); toggle(st.classes[idx]); }
  else if (e.key === 'Enter') { e.preventDefault(); save(); }
  else if (k === 'x') { st.chosen = new Set(); paintChosen(); save(); }
  else if (k === 's') { st.i++; show(); }
  else if (k === 'z') { undo(); }
});

load();
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=default_db())
    p.add_argument("--images", default=default_images())
    p.add_argument("--thumbs", default=None,
                   help="thumbnail cache (default: <images>/../thumbs)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081,
                   help="8080 is the dashboard")
    args = p.parse_args()

    images = Path(args.images)
    thumbs = Path(args.thumbs) if args.thumbs else images.parent / "thumbs"

    db = connect(args.db)
    n = db.execute("SELECT COUNT(*) FROM model_scores").fetchone()[0]
    if not n:
        sys.exit("model_scores is empty -- run measure_gate.py first to score "
                 "images, or there is nothing to review")
    print(f"{n} scored images available")
    print(f"thumbnails: {thumbs}")
    print(f"open http://{args.host}:{args.port}")

    import uvicorn
    uvicorn.run(build_app(args.db, images, thumbs),
                host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

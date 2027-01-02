"""
Worker metrics: one row per job for KEEP_DAYS, hourly totals after that.

The dashboard only reads today's rows and the watchdog only reads the newest, but
rows used to be kept forever: 47.5 million of them by January 2027, plus a JSONL
copy that nothing read. Older rows are now folded into `jobs_hourly`, which keeps
enough to see when throughput or the hit rate changed.

Every write runs on one background thread. Nothing here may block the worker's
event loop: in December 2026 a slow disk flush per row froze it for ~0.9s a job,
which timed out more than half of all label requests.
"""
from __future__ import annotations

import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger("xblock.metrics")

KEEP_DAYS = 30
PRUNE_INTERVAL = 3600  # seconds

# Until this moment (2027-01-02 14:22:15 UTC) labels_applied counted every label
# the worker tried to send, including those that never reached Ozone. Hours that
# start before it are flagged so their label totals are not taken at face value.
LABELS_ACCURATE_FROM = 1798899735

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    ts REAL, images INTEGER, labels_applied INTEGER, duration REAL,
    errors INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ts ON jobs(ts);
CREATE TABLE IF NOT EXISTS jobs_hourly (
    hour INTEGER PRIMARY KEY,           -- unix time at the start of the hour
    jobs INTEGER NOT NULL,
    images INTEGER NOT NULL,
    labels_applied INTEGER NOT NULL,
    errors INTEGER NOT NULL,
    duration_sum REAL NOT NULL,         -- average duration = duration_sum / jobs
    labels_overcounted INTEGER NOT NULL -- 1: includes labels that never reached Ozone
);
"""


def init_db(path: str) -> None:
    conn = sqlite3.connect(path)
    # WAL lets the dashboard read while the worker writes.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.close()


def retention_cutoff(now: float) -> int:
    """Start of the oldest hour whose individual rows are kept."""
    return int((now - KEEP_DAYS * 86400) // 3600) * 3600


def rollup_and_prune(conn: sqlite3.Connection, now: float) -> int:
    """Fold rows older than the cutoff into jobs_hourly. Returns rows removed.

    One transaction per hour of data, so an interruption can neither lose an hour
    nor count it twice, and the write lock is never held for long.
    """
    cutoff = retention_cutoff(now)
    removed = 0
    while True:
        oldest = conn.execute("SELECT MIN(ts) FROM jobs").fetchone()[0]
        if oldest is None or oldest >= cutoff:
            return removed
        hour = int(oldest // 3600) * 3600
        with conn:
            conn.execute(
                """INSERT INTO jobs_hourly
                   SELECT ?, COUNT(*), TOTAL(images), TOTAL(labels_applied),
                          TOTAL(errors), TOTAL(duration), ?
                   FROM jobs WHERE ts >= ? AND ts < ?
                   ON CONFLICT(hour) DO UPDATE SET
                       jobs = jobs + excluded.jobs,
                       images = images + excluded.images,
                       labels_applied = labels_applied + excluded.labels_applied,
                       errors = errors + excluded.errors,
                       duration_sum = duration_sum + excluded.duration_sum,
                       labels_overcounted = MAX(labels_overcounted, excluded.labels_overcounted)""",
                (hour, int(hour < LABELS_ACCURATE_FROM), hour, hour + 3600),
            )
            removed += conn.execute(
                "DELETE FROM jobs WHERE ts >= ? AND ts < ?", (hour, hour + 3600)
            ).rowcount


class MetricsWriter:
    """Queues rows from the event loop; one thread owns the connection."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._conn: sqlite3.Connection | None = None
        self._last_prune = 0.0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrics")
        init_db(path)

    def log(self, images: int, labels_applied: int, duration: float, errors: int = 0) -> None:
        """Returns immediately."""
        self._executor.submit(self._write, time.time(), images, labels_applied, duration, errors)

    def close(self) -> None:
        """Flush queued rows. Blocks, so call it off the event loop."""
        self._executor.submit(self._disconnect)
        self._executor.shutdown(wait=True)

    def _disconnect(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def _write(self, ts: float, images: int, labels_applied: int, duration: float, errors: int) -> None:
        try:
            if self._conn is None:
                self._conn = sqlite3.connect(self._path, timeout=5)
                # Skips the fsync on each commit. A power cut can lose the last
                # few rows of monitoring data but cannot corrupt the database.
                self._conn.execute("PRAGMA synchronous=NORMAL")
            with self._conn:
                self._conn.execute(
                    "INSERT INTO jobs (ts, images, labels_applied, duration, errors) VALUES (?,?,?,?,?)",
                    (ts, images, labels_applied, duration, errors),
                )
            if ts - self._last_prune >= PRUNE_INTERVAL:
                self._last_prune = ts
                removed = rollup_and_prune(self._conn, ts)
                if removed:
                    logger.info("rolled %d rows older than %d days into hourly totals", removed, KEEP_DAYS)
        except Exception as e:
            logger.warning("metrics db write failed: %s", e)
            # Reconnect on the next write rather than reuse a broken handle.
            self._disconnect()

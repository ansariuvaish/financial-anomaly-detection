"""SQLite storage for scored batches, analyst reviews and the alert log.

The file path comes from the ANOMALY_DB environment variable. On Streamlit Community Cloud the disk is
temporary, so the database resets when the app restarts; use a persistent path or a hosted database in production."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from . import BASE

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source TEXT, rule TEXT,
  n_rows INTEGER, n_flagged INTEGER, n_critical INTEGER, is_demo INTEGER);
CREATE TABLE IF NOT EXISTS txns (batch_id INTEGER, txn_id TEXT, row_no INTEGER, amount REAL,
  score_pca REAL, score_gmm REAL, score_lof REAL, util_pca REAL, util_gmm REAL, util_lof REAL,
  votes INTEGER, consensus_util REAL, utilization REAL, status TEXT, tier TEXT, action TEXT, reasons TEXT,
  amount_z REAL, true_label REAL, PRIMARY KEY (batch_id, txn_id));
CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id INTEGER, txn_id TEXT,
  decision TEXT, reviewer TEXT, note TEXT, reviewed_at TEXT);
CREATE TABLE IF NOT EXISTS alerts_log (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, batch_id INTEGER,
  channel TEXT, ok INTEGER, detail TEXT);
CREATE INDEX IF NOT EXISTS ix_txns_tier ON txns (batch_id, tier);
"""
DECISIONS = ("fraud", "false_alarm", "unsure")


def db_path() -> str:
    return os.environ.get("ANOMALY_DB", str(BASE / "data" / "anomaly.db"))


def _conn():
    p = db_path()
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    c = sqlite3.connect(p)
    c.executescript(SCHEMA)
    return c


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def save_batch(out: pd.DataFrame, source: str, rule: str, is_demo: bool = False) -> int:
    with closing(_conn()) as c:
        cur = c.execute("INSERT INTO batches (created_at, source, rule, n_rows, n_flagged, n_critical, is_demo) VALUES (?,?,?,?,?,?,?)",
                        (_now(), source, rule, len(out), int((out["status"] == "Flagged").sum()),
                         int((out["tier"] == "Critical").sum()), int(is_demo)))
        bid = cur.lastrowid
        cols = [r[1] for r in c.execute("PRAGMA table_info(txns)")][1:]
        out[cols].assign(batch_id=bid)[["batch_id"] + cols].to_sql("txns", c, if_exists="append", index=False, chunksize=5000)
        c.commit()
    return int(bid)


def list_batches() -> pd.DataFrame:
    with closing(_conn()) as c:
        return pd.read_sql("SELECT * FROM batches ORDER BY id DESC", c)


def batch_rows(batch_id: int) -> pd.DataFrame:
    """All rows of a batch with the latest review decision, if any."""
    q = """SELECT t.*, r.decision, r.reviewer, r.note, r.reviewed_at FROM txns t
           LEFT JOIN reviews r ON r.id = (SELECT MAX(id) FROM reviews WHERE batch_id = t.batch_id AND txn_id = t.txn_id)
           WHERE t.batch_id = ? ORDER BY CASE t.tier WHEN 'Critical' THEN 0 WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,
           t.utilization DESC"""
    with closing(_conn()) as c:
        return pd.read_sql(q, c, params=(int(batch_id),))


def add_reviews(batch_id: int, rows: list[dict]) -> int:
    n = 0
    with closing(_conn()) as c:
        for r in rows:
            if r["decision"] not in DECISIONS:
                raise ValueError(f"decision must be one of {DECISIONS}")
            ok = c.execute("SELECT 1 FROM txns WHERE batch_id=? AND txn_id=?", (int(batch_id), r["txn_id"])).fetchone()
            if not ok:
                raise KeyError(f"Transaction {r['txn_id']} is not in batch {batch_id}")
            c.execute("INSERT INTO reviews (batch_id, txn_id, decision, reviewer, note, reviewed_at) VALUES (?,?,?,?,?,?)",
                      (int(batch_id), r["txn_id"], r["decision"], r.get("reviewer") or "analyst", r.get("note") or "", _now()))
            n += 1
        c.commit()
    return n


def reviewed_all() -> pd.DataFrame:
    """Latest decision for every reviewed transaction in every batch."""
    q = """SELECT t.batch_id, t.txn_id, t.amount, t.utilization, t.tier, t.true_label, r.decision, r.reviewer, r.reviewed_at
           FROM reviews r JOIN txns t ON t.batch_id = r.batch_id AND t.txn_id = r.txn_id
           WHERE r.id = (SELECT MAX(id) FROM reviews WHERE batch_id = r.batch_id AND txn_id = r.txn_id)"""
    with closing(_conn()) as c:
        return pd.read_sql(q, c)


def log_alert(batch_id: int | None, channel: str, ok: bool, detail: str) -> None:
    with closing(_conn()) as c:
        c.execute("INSERT INTO alerts_log (created_at, batch_id, channel, ok, detail) VALUES (?,?,?,?,?)",
                  (_now(), batch_id, channel, int(ok), detail[:500]))
        c.commit()


def alerts_df() -> pd.DataFrame:
    with closing(_conn()) as c:
        return pd.read_sql("SELECT * FROM alerts_log ORDER BY id DESC LIMIT 200", c)

#!/usr/bin/env python3
"""Persistent SQLite state for the alternating optimizer pipeline."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PIPELINE_DIR = Path(__file__).resolve().parent
DB_PATH = PIPELINE_DIR / "state.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS targets (
    target_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    function_name TEXT,
    kind TEXT NOT NULL,
    language TEXT NOT NULL,
    impact_score REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    baseline_ms REAL,
    best_ms REAL,
    best_speedup REAL,
    best_engine TEXT,
    max_abs_err REAL,
    baseline_json TEXT,
    harness_dir TEXT,
    notes TEXT,
    best_metrics_json TEXT,
    best_source_path TEXT,
    best_cycle INTEGER,
    best_correct INTEGER,
    created_at REAL,
    updated_at REAL
);
CREATE TABLE IF NOT EXISTS cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_id TEXT NOT NULL,
    cycle INTEGER NOT NULL,
    engine TEXT NOT NULL,
    llm TEXT NOT NULL,
    candidate_path TEXT,
    correct INTEGER NOT NULL,
    latency_ms REAL,
    speedup REAL,
    score REAL,
    error TEXT,
    metrics_json TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    target_id TEXT,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS relay_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


MIGRATIONS = {
    "best_metrics_json": "TEXT",
    "best_source_path": "TEXT",
    "best_cycle": "INTEGER",
    "best_correct": "INTEGER",
}


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH), timeout=30)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    existing = {row[1] for row in con.execute("PRAGMA table_info(targets)").fetchall()}
    for col, typ in MIGRATIONS.items():
        if col not in existing:
            con.execute(f"ALTER TABLE targets ADD COLUMN {col} {typ}")
    con.commit()
    return con


def upsert_target(target: Dict[str, Any]) -> None:
    now = time.time()
    with connect() as con:
        existing = con.execute("SELECT target_id, status FROM targets WHERE target_id=?", (target["target_id"],)).fetchone()
        if existing:
            con.execute(
                """UPDATE targets SET source_path=?, function_name=?, kind=?, language=?, impact_score=?,
                   harness_dir=?, notes=?, updated_at=? WHERE target_id=?""",
                (
                    target["source_path"], target.get("function_name"), target["kind"], target["language"],
                    float(target.get("impact_score") or 0.0), target.get("harness_dir"),
                    target.get("notes"), now, target["target_id"],
                ),
            )
        else:
            con.execute(
                """INSERT INTO targets (target_id, source_path, function_name, kind, language, impact_score,
                   status, harness_dir, notes, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    target["target_id"], target["source_path"], target.get("function_name"),
                    target["kind"], target["language"], float(target.get("impact_score") or 0.0),
                    target.get("status", "QUEUED"), target.get("harness_dir"), target.get("notes"), now, now,
                ),
            )


def update_target(target_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [target_id]
    with connect() as con:
        con.execute(f"UPDATE targets SET {cols} WHERE target_id=?", vals)


def get_targets(status: Optional[str] = None) -> List[Dict[str, Any]]:
    with connect() as con:
        if status:
            rows = con.execute("SELECT * FROM targets WHERE status=? ORDER BY impact_score DESC, target_id", (status,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM targets ORDER BY impact_score DESC, target_id").fetchall()
        return [dict(r) for r in rows]


def get_target(target_id: str) -> Optional[Dict[str, Any]]:
    with connect() as con:
        row = con.execute("SELECT * FROM targets WHERE target_id=?", (target_id,)).fetchone()
        return dict(row) if row else None


def record_cycle(target_id: str, cycle: int, engine: str, llm: str, candidate_path: Optional[str],
                 correct: bool, latency_ms: Optional[float], speedup: Optional[float], score: Optional[float],
                 error: str, metrics: Dict[str, Any]) -> None:
    with connect() as con:
        con.execute(
            """INSERT INTO cycles (target_id, cycle, engine, llm, candidate_path, correct, latency_ms, speedup,
               score, error, metrics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                target_id, int(cycle), engine, llm, candidate_path, int(bool(correct)), latency_ms,
                speedup, score, error, json.dumps(metrics or {}), time.time(),
            ),
        )


def event(kind: str, payload: Dict[str, Any], target_id: Optional[str] = None) -> None:
    with connect() as con:
        con.execute(
            "INSERT INTO events (ts, kind, target_id, payload_json) VALUES (?,?,?,?)",
            (time.time(), kind, target_id, json.dumps(payload or {})),
        )


def set_relay_state(key: str, value: str) -> None:
    with connect() as con:
        con.execute("INSERT INTO relay_state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def get_relay_state(key: str, default: Optional[str] = None) -> Optional[str]:
    with connect() as con:
        row = con.execute("SELECT value FROM relay_state WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

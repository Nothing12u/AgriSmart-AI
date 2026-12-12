"""Small SQLite helper for prediction history (no personal data is stored)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from config import settings


def _conn(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or settings.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, "
                "module TEXT NOT NULL, summary TEXT NOT NULL, payload TEXT)")
    return con


def log_event(module: str, summary: str, payload: dict | None = None, path: Path | None = None) -> None:
    with _conn(path) as con:
        con.execute("INSERT INTO history (ts, module, summary, payload) VALUES (?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), module, summary,
                     json.dumps(payload or {}, default=str)))


def recent_events(limit: int = 10, path: Path | None = None) -> list[dict]:
    try:
        with _conn(path) as con:
            rows = con.execute("SELECT ts, module, summary FROM history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    except sqlite3.Error:
        return []
    return [{"time_utc": r[0], "module": r[1], "summary": r[2]} for r in rows]

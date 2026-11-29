"""A tiny SQLite key-value cache with expiry, so repeated searches cost nothing."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Cache:
    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if not enabled:
            return
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(path, check_same_thread=False, timeout=5.0)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS entries ("
                " key TEXT PRIMARY KEY, value TEXT NOT NULL, expires_at REAL NOT NULL)"
            )
            self._conn.execute("DELETE FROM entries WHERE expires_at < ?", (time.time(),))
            self._conn.commit()
        except sqlite3.Error as exc:
            logger.warning("Cache disabled, could not open %s: %s", path, exc)
            self.enabled = False
            self._conn = None

    @staticmethod
    def make_key(namespace: str, *parts: Any) -> str:
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
        return f"{namespace}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"

    def get(self, key: str) -> Any | None:
        if not self._conn:
            return None
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT value, expires_at FROM entries WHERE key = ?", (key,)
                ).fetchone()
        except sqlite3.Error as exc:
            logger.warning("Cache read failed: %s", exc)
            return None
        if row is None or row[1] < time.time():
            return None
        return json.loads(row[0])

    def set(self, key: str, value: Any, ttl: float) -> None:
        if not self._conn or ttl <= 0:
            return
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT OR REPLACE INTO entries (key, value, expires_at) VALUES (?, ?, ?)",
                    (key, json.dumps(value, ensure_ascii=False), time.time() + ttl),
                )
                self._conn.commit()
        except sqlite3.Error as exc:
            logger.warning("Cache write failed: %s", exc)

    def clear(self) -> None:
        if not self._conn:
            return
        with self._lock:
            self._conn.execute("DELETE FROM entries")
            self._conn.commit()

    def close(self) -> None:
        if self._conn:
            with self._lock:
                self._conn.close()
            self._conn = None

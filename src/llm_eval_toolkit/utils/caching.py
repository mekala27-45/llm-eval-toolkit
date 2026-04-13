"""SQLite-based disk cache for API responses."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path


class ResponseCache:
    """Persistent cache backed by SQLite.

    Args:
        db_path: Path to the SQLite database file.
        ttl_hours: Time-to-live for cache entries in hours.
    """

    def __init__(self, db_path: str | Path = ".cache/responses.db", ttl_hours: int = 24):
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_hours * 3600
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)

    @staticmethod
    def _make_key(provider: str, model: str, prompt: str) -> str:
        raw = f"{provider}:{model}:{prompt}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, provider: str, model: str, prompt: str) -> str | None:
        """Get a cached response, or None if not found / expired."""
        key = self._make_key(provider, model, prompt)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value, created_at FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        value, created_at = row
        if time.time() - created_at > self.ttl_seconds:
            self.delete(provider, model, prompt)
            return None
        return value

    def set(self, provider: str, model: str, prompt: str, response: str) -> None:
        """Store a response in the cache."""
        key = self._make_key(provider, model, prompt)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (key, value, created_at) VALUES (?, ?, ?)",
                (key, response, time.time()),
            )

    def delete(self, provider: str, model: str, prompt: str) -> None:
        """Delete a cache entry."""
        key = self._make_key(provider, model, prompt)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))

    def clear(self) -> None:
        """Clear all cache entries."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache")

    def stats(self) -> dict[str, int]:
        """Return cache statistics."""
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            cutoff = time.time() - self.ttl_seconds
            valid = conn.execute(
                "SELECT COUNT(*) FROM cache WHERE created_at > ?", (cutoff,)
            ).fetchone()[0]
        return {"total": total, "valid": valid, "expired": total - valid}

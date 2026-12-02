"""SQLite response cache for external teacher calls."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from evoca.paths import project_root, safe_join
from evoca.teachers.base import TeacherReply


def make_cache_key(
    prompt: str,
    model: str,
    schema: type[BaseModel] | None = None,
) -> str:
    schema_str = (
        json.dumps(schema.model_json_schema(), sort_keys=True) if schema is not None else ""
    )
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(schema_str.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(prompt.encode("utf-8"))
    return digest.hexdigest()


class TeacherCache:
    """Persistent SHA-256 keyed cache for external teacher replies."""

    def __init__(self, db_path: Path | str = "runs/teacher_cache.db") -> None:
        self.db_path = safe_join(project_root(), db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    cache_key TEXT PRIMARY KEY,
                    reply_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def get(self, cache_key: str) -> TeacherReply | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT reply_json FROM cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
        if row is None:
            return None
        reply = TeacherReply.model_validate_json(str(row["reply_json"]))
        reply.cached = True
        return reply

    def put(self, cache_key: str, reply: TeacherReply) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cache (cache_key, reply_json, created_at)
                VALUES (?, ?, ?)
                """,
                (cache_key, reply.model_dump_json(), datetime.now(UTC).isoformat()),
            )

"""SQLite-backed archive and GEPA-style Pareto parent sampler."""

from __future__ import annotations

import json
import os
import random
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evoca.core.events import EvolutionEvent
from evoca.core.types import Candidate, EvalResult, SplitName, StageName
from evoca.paths import project_root, safe_join


class Archive:
    """Persistent store for candidates, evaluations, champions, events, and teacher calls."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        raw_path = (
            db_path if db_path is not None else os.environ.get("EVOCA_DB_PATH", "runs/evoca.db")
        )
        self.db_path = safe_join(project_root(), raw_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS candidates (
                    id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL,
                    parent_ids TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    per_task TEXT NOT NULL,
                    mean REAL NOT NULL,
                    metrics TEXT NOT NULL,
                    traces_path TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evals_cand_split ON evals(candidate_id, split);
                CREATE TABLE IF NOT EXISTS champions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stage TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    mean_score REAL NOT NULL,
                    promoted_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_champions_stage ON champions(stage, id);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    iteration INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, id);
                CREATE TABLE IF NOT EXISTS teacher_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    backend TEXT NOT NULL,
                    model TEXT NOT NULL,
                    role TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    latency_s REAL NOT NULL,
                    cached INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_candidate(self, cand: Candidate) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO candidates
                (id, stage, parent_ids, payload, created_by, rationale, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cand.id,
                    cand.stage,
                    json.dumps(cand.parent_ids, ensure_ascii=False),
                    json.dumps(cand.payload, ensure_ascii=False),
                    cand.created_by,
                    cand.rationale,
                    cand.created_at.isoformat(),
                ),
            )

    def _row_to_candidate(self, row: sqlite3.Row) -> Candidate:
        return Candidate(
            id=str(row["id"]),
            stage=row["stage"],
            parent_ids=json.loads(str(row["parent_ids"])),
            payload=json.loads(str(row["payload"])),
            created_by=str(row["created_by"]),
            rationale=str(row["rationale"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
        )

    def get_candidate(self, candidate_id: str) -> Candidate | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        return self._row_to_candidate(row) if row is not None else None

    def list_candidates(self, stage: StageName | None = None) -> list[Candidate]:
        with self._connect() as conn:
            if stage is None:
                rows = conn.execute("SELECT * FROM candidates ORDER BY created_at ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM candidates WHERE stage = ? ORDER BY created_at ASC", (stage,)
                ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def save_eval(self, res: EvalResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evals
                (candidate_id, split, per_task, mean, metrics, traces_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    res.candidate_id,
                    res.split,
                    json.dumps(res.per_task, ensure_ascii=False),
                    float(res.mean),
                    json.dumps(res.metrics, ensure_ascii=False),
                    res.traces_path,
                    res.created_at.isoformat(),
                ),
            )

    def _row_to_eval(self, row: sqlite3.Row) -> EvalResult:
        return EvalResult(
            candidate_id=str(row["candidate_id"]),
            split=row["split"],
            per_task=json.loads(str(row["per_task"])),
            mean=float(row["mean"]),
            metrics=json.loads(str(row["metrics"])),
            traces_path=str(row["traces_path"]) if row["traces_path"] is not None else None,
            created_at=datetime.fromisoformat(str(row["created_at"])),
        )

    def get_latest_eval(self, candidate_id: str, split: SplitName) -> EvalResult | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM evals
                WHERE candidate_id = ? AND split = ?
                ORDER BY id DESC LIMIT 1
                """,
                (candidate_id, split),
            ).fetchone()
        return self._row_to_eval(row) if row is not None else None

    def list_evals(
        self,
        stage: StageName | None = None,
        split: SplitName | None = None,
    ) -> list[EvalResult]:
        query = "SELECT e.* FROM evals e"
        params: list[Any] = []
        clauses: list[str] = []
        if stage is not None:
            query += " JOIN candidates c ON c.id = e.candidate_id"
            clauses.append("c.stage = ?")
            params.append(stage)
        if split is not None:
            clauses.append("e.split = ?")
            params.append(split)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY e.id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_eval(r) for r in rows]

    def set_champion(self, stage: StageName, candidate_id: str, mean_score: float) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO champions (stage, candidate_id, mean_score, promoted_at)
                VALUES (?, ?, ?, ?)
                """,
                (stage, candidate_id, float(mean_score), now),
            )

    def get_champion(self, stage: StageName) -> Candidate | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT candidate_id FROM champions
                WHERE stage = ?
                ORDER BY id DESC LIMIT 1
                """,
                (stage,),
            ).fetchone()
        if row is None:
            return None
        return self.get_candidate(str(row["candidate_id"]))

    def list_champion_history(self, stage: StageName) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT candidate_id, mean_score, promoted_at
                FROM champions WHERE stage = ? ORDER BY id ASC
                """,
                (stage,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_event(self, ev: EvolutionEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (run_id, stage, iteration, event_type, message, data, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.run_id,
                    ev.stage,
                    ev.iteration,
                    ev.event_type,
                    ev.message,
                    json.dumps(ev.data, ensure_ascii=False),
                    ev.created_at.isoformat(),
                ),
            )

    def list_events(
        self,
        run_id: str | None = None,
        stage: str | None = None,
        limit: int = 200,
    ) -> list[EvolutionEvent]:
        query = "SELECT * FROM events"
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if stage is not None:
            clauses.append("stage = ?")
            params.append(stage)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        events = [
            EvolutionEvent(
                run_id=str(r["run_id"]),
                stage=str(r["stage"]),
                iteration=int(r["iteration"]),
                event_type=str(r["event_type"]),
                message=str(r["message"]),
                data=json.loads(str(r["data"])),
                created_at=datetime.fromisoformat(str(r["created_at"])),
            )
            for r in rows
        ]
        events.reverse()
        return events

    def record_teacher_call(
        self,
        backend: str,
        model: str,
        role: str,
        prompt_hash: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        latency_s: float,
        cached: bool,
        status: str,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO teacher_calls (
                    backend, model, role, prompt_hash,
                    input_tokens, output_tokens, total_tokens,
                    latency_s, cached, status, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    backend,
                    model,
                    role,
                    prompt_hash,
                    input_tokens,
                    output_tokens,
                    total_tokens,
                    latency_s,
                    1 if cached else 0,
                    status,
                    error,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def list_teacher_calls(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM teacher_calls ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def select_pareto_parents(
        self,
        stage: StageName,
        split: SplitName = "dev",
        k: int = 2,
        seed: int | None = None,
    ) -> list[Candidate]:
        """GEPA-style Pareto frontier sampling over per-task scores."""
        cands = self.list_candidates(stage)
        if not cands:
            return []
        cand_map = {c.id: c for c in cands}

        latest_evals: dict[str, EvalResult] = {}
        for ev in self.list_evals(stage=stage, split=split):
            latest_evals[ev.candidate_id] = ev

        if not latest_evals:
            champ = self.get_champion(stage)
            return [champ] if champ else [cands[-1]]

        # Count how many tasks each candidate achieves the maximum score on.
        all_tasks: set[str] = set()
        for ev in latest_evals.values():
            all_tasks.update(ev.per_task.keys())

        win_counts: dict[str, int] = {cid: 0 for cid in latest_evals}
        for task_id in all_tasks:
            best_score = max(
                ev.per_task.get(task_id, float("-inf")) for ev in latest_evals.values()
            )
            for cid, ev in latest_evals.items():
                if ev.per_task.get(task_id, float("-inf")) >= best_score - 1e-9:
                    win_counts[cid] += 1

        frontier = [cid for cid, wins in win_counts.items() if wins > 0 and cid in cand_map]
        if not frontier:
            ordered = sorted(latest_evals.items(), key=lambda item: item[1].mean, reverse=True)
            return [cand_map[cid] for cid, _ in ordered[:k] if cid in cand_map]

        rng = random.Random(seed)
        weights = [float(win_counts[cid]) for cid in frontier]
        chosen_ids: list[str] = []
        pool = list(frontier)
        pool_weights = list(weights)
        while pool and len(chosen_ids) < k:
            picked = rng.choices(pool, weights=pool_weights, k=1)[0]
            chosen_ids.append(picked)
            idx = pool.index(picked)
            pool.pop(idx)
            pool_weights.pop(idx)
        return [cand_map[cid] for cid in chosen_ids]

    def save_stage_artifact(self, stage: StageName, name: str, content: str) -> Path:
        art_path = safe_join(project_root(), "artifacts", stage, name)
        art_path.parent.mkdir(parents=True, exist_ok=True)
        art_path.write_text(content, encoding="utf-8")
        return art_path

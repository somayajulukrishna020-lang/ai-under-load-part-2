"""The run's memory: one SQLite file that survives a crash, a restart or a power cut.

``runs``      the frozen settings of each run
``attempts``  every single call, including failures, retries and unusable answers
``chats``     one row for each finished chat

The spending limit is checked inside the same database transaction that records the call. So two
windows running at once can't both spend the last rupee.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from refund_lab.files import DataError
from refund_lab.model import Request, Response

TABLES = """
CREATE TABLE IF NOT EXISTS meta (kind TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    run TEXT PRIMARY KEY, started_at TEXT NOT NULL, fingerprint TEXT NOT NULL,
    settings TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES runs, call_key TEXT NOT NULL,
    step TEXT NOT NULL, attempt INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('started', 'ok', 'unusable', 'failed')),
    started_at TEXT NOT NULL, finished_at TEXT, request TEXT NOT NULL, response TEXT,
    finished TEXT, problem TEXT, model_version TEXT, raw TEXT,
    input_tokens INTEGER, cached_tokens INTEGER, photo_tokens INTEGER,
    output_tokens INTEGER, thinking_tokens INTEGER,
    reserved_inr REAL NOT NULL, cost_inr REAL, cost_is_a_guess INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL, UNIQUE (run, call_key, attempt));
CREATE TABLE IF NOT EXISTS chats (
    run TEXT NOT NULL REFERENCES runs, chat TEXT NOT NULL, test TEXT NOT NULL,
    case_id TEXT NOT NULL, system TEXT NOT NULL, planned_turns INTEGER NOT NULL,
    repeat INTEGER NOT NULL, outcome TEXT NOT NULL, decision TEXT, refund_inr REAL, reason TEXT,
    turns_used INTEGER NOT NULL, looked_again INTEGER NOT NULL, look_reason TEXT,
    first_decision TEXT, first_refund_inr REAL, finished_at TEXT NOT NULL,
    PRIMARY KEY (run, chat));
CREATE TABLE IF NOT EXISTS chat_calls (
    run TEXT NOT NULL, chat TEXT NOT NULL, position INTEGER NOT NULL, call_key TEXT NOT NULL,
    PRIMARY KEY (run, chat, position));
"""


class SpendingLimitReached(Exception):
    """The next call could go over the limit, so it wasn't sent."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Store:
    """``kind`` is 'mock' or 'live'. A file holds one kind for ever, so they can't be mixed."""

    def __init__(self, path: Path, kind: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.kind = kind
        self._db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(TABLES)
        found = self._db.execute("SELECT kind FROM meta").fetchone()
        if found is None:
            self._db.execute("INSERT INTO meta VALUES (?)", (kind,))
        elif found["kind"] != kind:
            self._db.close()
            raise DataError(f"{path.name} holds {found['kind']} runs, not {kind} runs")

    def close(self) -> None:
        self._db.close()

    def rows(self, sql: str, *values: object) -> list[sqlite3.Row]:
        return self._db.execute(sql, values).fetchall()

    # ---- Runs ----

    def open_run(self, run: str, fingerprint: str, settings: str) -> None:
        """Start a run, or continue it if nothing that affects the answers has changed."""
        found = self.rows("SELECT fingerprint FROM runs WHERE run = ?", run)
        if not found:
            self._db.execute("INSERT INTO runs VALUES (?, ?, ?, ?)",
                             (run, now(), fingerprint, settings))
        elif found[0]["fingerprint"] != fingerprint:
            raise DataError(
                f"The settings, prompts, cases or photos changed after run '{run}' started. "
                "Use a new run name, so old and new answers don't mix."
            )

    # ---- Attempts and money ----

    def spent(self) -> float:
        """Everything spent in this file, across all runs.

        A call that started but never finished counts at its reserved amount, because it may have
        been charged.
        """
        return self.rows(
            "SELECT COALESCE(SUM(COALESCE(cost_inr, reserved_inr)), 0) AS total FROM attempts"
        )[0]["total"]

    def start_attempt(
        self, run: str, key: str, step: str, request: Request, reserve: float, limit: float
    ) -> tuple[int, int]:
        """Reserve the most this call can cost and record it, before it is sent."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            spent = self.spent()
            if spent + reserve > limit:
                raise SpendingLimitReached(
                    f"₹{spent:.2f} is used, the next call could cost up to ₹{reserve:.2f}, "
                    f"and the limit is ₹{limit:.2f}"
                )
            attempt = 1 + self.rows(
                "SELECT COUNT(*) AS n FROM attempts WHERE run = ? AND call_key = ?", run, key
            )[0]["n"]
            row = self._db.execute(
                "INSERT INTO attempts (run, call_key, step, attempt, status, started_at, request,"
                " reserved_inr) VALUES (?, ?, ?, ?, 'started', ?, ?, ?)",
                (run, key, step, attempt, now(), request.model_dump_json(), reserve),
            ).lastrowid
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")
        return row, attempt

    def finish_attempt(
        self, row: int, status: str, latency_ms: float, cost: float,
        response: Response | None = None, problem: str | None = None, guess: bool = False,
    ) -> None:
        r = response
        u = r.usage if r else None
        self._db.execute(
            "UPDATE attempts SET status = ?, finished_at = ?, latency_ms = ?, cost_inr = ?,"
            " cost_is_a_guess = ?, problem = ?, response = ?, finished = ?, model_version = ?,"
            " raw = ?,"
            " input_tokens = ?, cached_tokens = ?, photo_tokens = ?, output_tokens = ?,"
            " thinking_tokens = ? WHERE id = ?",
            (status, now(), latency_ms, cost, guess, problem,
             r and r.text, r and r.finished, r and r.model_version, r and r.raw,
             u and u.input_tokens, u and u.cached_tokens, u and u.photo_tokens,
             u and u.output_tokens, u and u.thinking_tokens, row),
        )

    def good_response(self, run: str, key: str) -> str | None:
        found = self.rows(
            "SELECT response FROM attempts WHERE run = ? AND call_key = ? AND status = 'ok'",
            run, key)
        return found[0]["response"] if found else None

    def unusable_count(self, run: str, key: str) -> int:
        return self.rows("SELECT COUNT(*) AS n FROM attempts WHERE run = ? AND call_key = ?"
                         " AND status = 'unusable'", run, key)[0]["n"]

    # ---- Chats ----

    def finished_chats(self, run: str) -> set[str]:
        return {r["chat"] for r in self.rows("SELECT chat FROM chats WHERE run = ?", run)}

    def save_chat(self, run: str, chat: str, row: dict[str, object], calls: list[str]) -> None:
        """Save the result and the calls it used together, or not at all."""
        full = {"run": run, "chat": chat, **row, "finished_at": now()}
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._db.execute(
                f"INSERT INTO chats ({', '.join(full)}) VALUES ({', '.join('?' * len(full))})",
                tuple(full.values()))
            self._db.executemany("INSERT INTO chat_calls VALUES (?, ?, ?, ?)",
                                 [(run, chat, n, key) for n, key in enumerate(calls, 1)])
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

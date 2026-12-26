"""Transactional decision audit log & idempotency store (PostgreSQL 18 + isolated SQLite backend)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Protocol


class AuditConflictError(Exception):
    """Raised when request_id already exists with a different request_hash (HTTP 409)."""


class AuditWriteError(Exception):
    """Raised when persisting the audit record fails and must roll back (HTTP 503)."""


class AuditStore(Protocol):
    simulate_write_failure: bool

    def ping(self) -> bool: ...

    def get_by_request_id(self, request_id: str) -> dict[str, Any] | None: ...

    def get_by_trace_id(self, trace_id: str) -> dict[str, Any] | None: ...

    def save_decision(self, record: dict[str, Any]) -> dict[str, Any]: ...


class SqliteAuditStore:
    """Thread-safe SQLite transactional audit store for isolated local/demo/pytest runs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.Lock()
        self.simulate_write_failure = False
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_audit_log (
                    trace_id TEXT PRIMARY KEY,
                    request_id TEXT UNIQUE NOT NULL,
                    request_hash TEXT NOT NULL,
                    application_id INTEGER NOT NULL,
                    feature_version TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    scorecard_points INTEGER NOT NULL,
                    pd_scorecard REAL NOT NULL,
                    pd_lgbm REAL,
                    risk_grade TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    response_payload TEXT NOT NULL,
                    evidence_payload TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["response_payload"] = json.loads(d["response_payload"])
        d["evidence_payload"] = json.loads(d["evidence_payload"])
        return d

    def get_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM decision_audit_log WHERE request_id = ?", (request_id,)
            ).fetchone()
            return self._row_to_dict(row)

    def get_by_trace_id(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM decision_audit_log WHERE trace_id = ?", (trace_id,)
            ).fetchone()
            return self._row_to_dict(row)

    def save_decision(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM decision_audit_log WHERE request_id = ?", (record["request_id"],)
            ).fetchone()
            if existing is not None:
                parsed = self._row_to_dict(existing)
                assert parsed is not None
                if parsed["request_hash"] != record["request_hash"]:
                    raise AuditConflictError("Idempotency conflict: request_id reused with different payload")
                return parsed

            if self.simulate_write_failure:
                self._conn.rollback()
                raise AuditWriteError("Simulated audit write failure; transaction rolled back")

            try:
                self._conn.execute(
                    """
                    INSERT INTO decision_audit_log (
                        trace_id, request_id, request_hash, application_id, feature_version,
                        policy_version, run_id, scorecard_points, pd_scorecard, pd_lgbm,
                        risk_grade, decision, response_payload, evidence_payload, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["trace_id"],
                        record["request_id"],
                        record["request_hash"],
                        int(record["application_id"]),
                        record["feature_version"],
                        record["policy_version"],
                        record["run_id"],
                        int(record["scorecard_points"]),
                        float(record["pd_scorecard"]),
                        float(record["pd_lgbm"]) if record.get("pd_lgbm") is not None else None,
                        record["risk_grade"],
                        record["decision"],
                        json.dumps(record["response_payload"], ensure_ascii=False),
                        json.dumps(record["evidence_payload"], ensure_ascii=False),
                        float(record["latency_ms"]),
                    ),
                )
                self._conn.commit()
                return record
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                existing2 = self._conn.execute(
                    "SELECT * FROM decision_audit_log WHERE request_id = ?", (record["request_id"],)
                ).fetchone()
                if existing2 is not None:
                    parsed2 = self._row_to_dict(existing2)
                    assert parsed2 is not None
                    if parsed2["request_hash"] != record["request_hash"]:
                        raise AuditConflictError("Idempotency conflict") from exc
                    return parsed2
                raise AuditWriteError(f"Audit write integrity failure: {exc}") from exc
            except Exception as exc:
                self._conn.rollback()
                raise AuditWriteError(f"Audit write failed: {exc}") from exc


class PostgresAuditStore:
    """PostgreSQL 18 transactional audit store backed by credit.decision_audit_log."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self.simulate_write_failure = False

    def _connect(self):
        import psycopg2

        return psycopg2.connect(self._database_url)

    def ping(self) -> bool:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception:
            return False

    @staticmethod
    def _tuple_to_dict(cols: list[str], row: tuple[Any, ...] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(zip(cols, row, strict=True))
        if isinstance(d.get("response_payload"), str):
            d["response_payload"] = json.loads(d["response_payload"])
        if isinstance(d.get("evidence_payload"), str):
            d["evidence_payload"] = json.loads(d["evidence_payload"])
        return d

    def get_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM credit.decision_audit_log WHERE request_id = %s", (request_id,))
            row = cur.fetchone()
            cols = [desc[0] for desc in cur.description] if cur.description else []
            return self._tuple_to_dict(cols, row)

    def get_by_trace_id(self, trace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM credit.decision_audit_log WHERE trace_id = %s", (trace_id,))
            row = cur.fetchone()
            cols = [desc[0] for desc in cur.description] if cur.description else []
            return self._tuple_to_dict(cols, row)

    def save_decision(self, record: dict[str, Any]) -> dict[str, Any]:
        if self.simulate_write_failure:
            raise AuditWriteError("Simulated PostgreSQL audit write failure")
        import psycopg2

        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO credit.decision_audit_log (
                        trace_id, request_id, request_hash, application_id, feature_version,
                        policy_version, run_id, scorecard_points, pd_scorecard, pd_lgbm,
                        risk_grade, decision, response_payload, evidence_payload, latency_ms
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        record["trace_id"],
                        record["request_id"],
                        record["request_hash"],
                        int(record["application_id"]),
                        record["feature_version"],
                        record["policy_version"],
                        record["run_id"],
                        int(record["scorecard_points"]),
                        float(record["pd_scorecard"]),
                        float(record["pd_lgbm"]) if record.get("pd_lgbm") is not None else None,
                        record["risk_grade"],
                        record["decision"],
                        json.dumps(record["response_payload"], ensure_ascii=False),
                        json.dumps(record["evidence_payload"], ensure_ascii=False),
                        float(record["latency_ms"]),
                    ),
                )
                conn.commit()
                return record
        except psycopg2.errors.UniqueViolation as exc:
            existing = self.get_by_request_id(record["request_id"])
            if existing is not None:
                if existing["request_hash"] != record["request_hash"]:
                    raise AuditConflictError("Idempotency conflict") from exc
                return existing
            raise AuditWriteError(f"Unique constraint violation: {exc}") from exc
        except Exception as exc:
            raise AuditWriteError(f"PostgreSQL audit write failed: {exc}") from exc

"""
FarmRisk.AI — API: Immutable Audit-Log Store.

Every risk score and quote must be reproducible and tamper-evident — this is the
XAI/"Transparency Report" backbone and the store behind ``GET /v1/audit-log/{id}``.

Immutability is enforced two ways:
  1. **Append-only interface.** There is a ``write_record`` and a ``get_record``;
     there is deliberately no update or delete method.
  2. **Hash chaining.** Each record stores the SHA-256 of the previous record
     plus a canonical serialisation of its own payload. Altering any historical
     record breaks every subsequent hash, so ``verify_chain`` can detect
     retroactive edits made directly against the database.

The log lives in the same ``farmrisk.db`` and is created idempotently, so it can
be introduced without a separate migration step.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "farmrisk.db"

LOGGER = logging.getLogger("farmrisk.api.audit")

GENESIS_HASH = "0" * 64

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS audit_log (
    audit_id      TEXT    PRIMARY KEY,
    seq           INTEGER NOT NULL,
    created_utc   TEXT    NOT NULL,
    endpoint      TEXT    NOT NULL,
    subject_ref   TEXT,                 -- e.g. asset_code or referenced audit_id
    request_json  TEXT    NOT NULL,
    response_json TEXT    NOT NULL,
    logic_json    TEXT    NOT NULL,     -- the decision logic / provenance block
    prev_hash     TEXT    NOT NULL,
    record_hash   TEXT    NOT NULL,
    UNIQUE (seq)
)
"""


@dataclass
class AuditRecord:
    audit_id: str
    seq: int
    created_utc: str
    endpoint: str
    subject_ref: Optional[str]
    request: dict
    response: dict
    logic: dict
    prev_hash: str
    record_hash: str

    def to_dict(self) -> dict:
        return {
            "audit_id": self.audit_id,
            "seq": self.seq,
            "created_utc": self.created_utc,
            "endpoint": self.endpoint,
            "subject_ref": self.subject_ref,
            "request": self.request,
            "response": self.response,
            "logic": self.logic,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
        }


class AuditLog:
    """Append-only, hash-chained decision log backed by SQLite."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._ensure_table()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _ensure_table(self) -> None:
        conn = self._connect()
        try:
            conn.execute(_CREATE_SQL)
            conn.commit()
        finally:
            conn.close()

    # -- canonical hashing --------------------------------------------------- #

    @staticmethod
    def _canonical(payload: dict) -> str:
        """Deterministic JSON serialisation for reproducible hashing."""
        return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                          default=str)

    @classmethod
    def _hash_record(
        cls, audit_id: str, seq: int, created_utc: str, endpoint: str,
        subject_ref: Optional[str], request: dict, response: dict, logic: dict,
        prev_hash: str,
    ) -> str:
        body = cls._canonical({
            "audit_id": audit_id, "seq": seq, "created_utc": created_utc,
            "endpoint": endpoint, "subject_ref": subject_ref,
            "request": request, "response": response, "logic": logic,
            "prev_hash": prev_hash,
        })
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    # -- write --------------------------------------------------------------- #

    def write_record(
        self,
        endpoint: str,
        request: dict,
        response: dict,
        logic: dict,
        subject_ref: Optional[str] = None,
    ) -> AuditRecord:
        """Append an immutable, hash-chained decision record; return it."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT seq, record_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_seq, prev_hash = (row[0], row[1]) if row else (0, GENESIS_HASH)
            seq = prev_seq + 1
            audit_id = uuid.uuid4().hex
            created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

            record_hash = self._hash_record(
                audit_id, seq, created_utc, endpoint, subject_ref,
                request, response, logic, prev_hash,
            )
            conn.execute(
                "INSERT INTO audit_log (audit_id, seq, created_utc, endpoint, "
                "subject_ref, request_json, response_json, logic_json, prev_hash, "
                "record_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    audit_id, seq, created_utc, endpoint, subject_ref,
                    self._canonical(request), self._canonical(response),
                    self._canonical(logic), prev_hash, record_hash,
                ),
            )
            conn.commit()
            LOGGER.info("Audit record %s (seq %d, %s) written.", audit_id, seq, endpoint)
            return AuditRecord(
                audit_id=audit_id, seq=seq, created_utc=created_utc, endpoint=endpoint,
                subject_ref=subject_ref, request=request, response=response, logic=logic,
                prev_hash=prev_hash, record_hash=record_hash,
            )
        finally:
            conn.close()

    # -- read ---------------------------------------------------------------- #

    def get_record(self, audit_id: str) -> Optional[AuditRecord]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT audit_id, seq, created_utc, endpoint, subject_ref, "
                "request_json, response_json, logic_json, prev_hash, record_hash "
                "FROM audit_log WHERE audit_id = ?", (audit_id,)
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return AuditRecord(
            audit_id=row[0], seq=row[1], created_utc=row[2], endpoint=row[3],
            subject_ref=row[4],
            request=json.loads(row[5]), response=json.loads(row[6]),
            logic=json.loads(row[7]), prev_hash=row[8], record_hash=row[9],
        )

    def verify_chain(self) -> Dict[str, object]:
        """Recompute the hash chain; report the first break if any.

        Returns ``{"valid": bool, "n_records": int, "broken_at_seq": int|None}``.
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT audit_id, seq, created_utc, endpoint, subject_ref, "
                "request_json, response_json, logic_json, prev_hash, record_hash "
                "FROM audit_log ORDER BY seq ASC"
            ).fetchall()
        finally:
            conn.close()

        prev_hash = GENESIS_HASH
        for row in rows:
            recomputed = self._hash_record(
                row[0], row[1], row[2], row[3], row[4],
                json.loads(row[5]), json.loads(row[6]), json.loads(row[7]),
                prev_hash,
            )
            if row[8] != prev_hash or row[9] != recomputed:
                return {"valid": False, "n_records": len(rows), "broken_at_seq": row[1]}
            prev_hash = row[9]
        return {"valid": True, "n_records": len(rows), "broken_at_seq": None}

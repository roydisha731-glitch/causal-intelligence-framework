"""SQLite WAL security & multi-user metadata store with idempotent versioned migrations (v1 -> v2)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cif.security.models import (
    AuditEventRecord,
    Role,
    SessionSummary,
    UserSummary,
    Visibility,
    VisibilityRecord,
)

_SCHEMA_V2_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL DEFAULT '',
    email TEXT UNIQUE,
    date_of_birth_enc TEXT,
    role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer', 'user')),
    password_hash TEXT,
    access_code_hash TEXT,
    access_code_key_id TEXT,
    email_verified INTEGER NOT NULL DEFAULT 1,
    email_verified_at TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    expires_at TEXT,
    storage_quota_bytes INTEGER NOT NULL DEFAULT 104857600,
    storage_used_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT,
    created_by TEXT,
    last_login_at TEXT,
    failed_login_count INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    deleted_at TEXT,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer', 'user')),
    csrf_token TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    revoked_at TEXT,
    ip_address TEXT,
    device_label TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);

CREATE TABLE IF NOT EXISTS otp_challenges (
    challenge_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    email TEXT NOT NULL,
    purpose TEXT NOT NULL CHECK (purpose IN ('email_verification', 'password_reset')),
    code_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    resend_available_at TEXT NOT NULL,
    consumed_at TEXT,
    created_at TEXT NOT NULL,
    request_ip TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_otp_email_purpose ON otp_challenges(email, purpose, created_at DESC);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    token_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    email TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    resend_available_at TEXT NOT NULL,
    consumed_at TEXT,
    created_at TEXT NOT NULL,
    request_ip TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pwd_reset_email_time ON password_reset_tokens(email, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pwd_reset_token_hash ON password_reset_tokens(token_hash);

CREATE TABLE IF NOT EXISTS artifact_visibility (
    artifact_type TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    visibility TEXT NOT NULL CHECK (visibility IN ('private', 'reviewer_demo', 'published_public', 'reviewer_sandbox')),
    owner_id TEXT,
    allow_raw_preview INTEGER NOT NULL DEFAULT 0,
    published_by TEXT,
    published_at TEXT,
    updated_at TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (artifact_type, artifact_id)
);

CREATE INDEX IF NOT EXISTS idx_visibility_level ON artifact_visibility(visibility);
CREATE INDEX IF NOT EXISTS idx_visibility_owner ON artifact_visibility(owner_id);

CREATE TABLE IF NOT EXISTS workspace_artifacts (
    workspace_id TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    parent_dataset_id TEXT,
    storage_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    deleted_at TEXT,
    PRIMARY KEY (workspace_id, artifact_type, artifact_id)
);

CREATE INDEX IF NOT EXISTS idx_ws_artifacts_owner ON workspace_artifacts(owner_id);

CREATE TABLE IF NOT EXISTS compute_usage_ledger (
    usage_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_compute_user_time ON compute_usage_ledger(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    request_id TEXT,
    actor_id TEXT,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    status_code INTEGER,
    client_ip TEXT,
    outcome TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_events(timestamp DESC);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class SecurityStore:
    """Thread-safe SQLite WAL repository for CIF multi-user auth, OTP, RBAC, and workspace telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _initialize(self) -> None:
        with self._lock:
            with self._connect() as conn:
                existing_mig = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
                ).fetchone()
                existing_users = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='users'"
                ).fetchone()
                needs_v1_migration = (
                    existing_mig is not None
                    and existing_users is not None
                    and conn.execute("SELECT version FROM schema_migrations WHERE version = 2").fetchone() is None
                )
            if needs_v1_migration:
                self._migrate_v1_to_v2_atomic()

            with self._connect() as conn:
                conn.executescript(_SCHEMA_V2_SQL)
                # Ensure access_code_key_id exists on any pre-existing v2 database (v2 -> v3 additive upgrade)
                user_cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
                if "access_code_key_id" not in user_cols:
                    conn.execute("ALTER TABLE users ADD COLUMN access_code_key_id TEXT;")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_users_code_key_id ON users(access_code_key_id);")
                for ver in (1, 2, 3, 4):
                    if conn.execute("SELECT version FROM schema_migrations WHERE version = ?", (ver,)).fetchone() is None:
                        conn.execute(
                            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                            (ver, _now_iso()),
                        )

    @staticmethod
    def _split_sql_statements(sql_script: str) -> list[str]:
        return [stmt.strip() for stmt in sql_script.split(";") if stmt.strip()]

    def _migrate_v1_to_v2_atomic(self) -> None:
        """Atomic, rollback-safe migration from v1 (admin/reviewer) to v2 (admin/reviewer/user + OTP + quotas).

        Creates an automatic backup copy before migrating and runs all DDL/DML inside a single
        explicit BEGIN IMMEDIATE ... COMMIT transaction (never calling executescript(), which
        issues an implicit COMMIT in Python sqlite3).
        """
        if self.db_path.exists():
            backup_path = self.db_path.with_suffix(self.db_path.suffix + ".v1.bak")
            if not backup_path.exists():
                shutil.copy2(self.db_path, backup_path)

        raw_conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None, check_same_thread=False)
        raw_conn.row_factory = sqlite3.Row
        try:
            raw_conn.execute("PRAGMA foreign_keys=OFF;")
            raw_conn.execute("BEGIN IMMEDIATE;")
            now = _now_iso()
            raw_conn.execute("ALTER TABLE users RENAME TO users_v1_backup;")
            raw_conn.execute("ALTER TABLE sessions RENAME TO sessions_v1_backup;")
            for stmt in self._split_sql_statements(_SCHEMA_V2_SQL):
                raw_conn.execute(stmt)
            raw_conn.execute(
                """
                INSERT INTO users (
                    user_id, username, full_name, email, role, password_hash, access_code_hash,
                    email_verified, email_verified_at, is_active, expires_at, created_at, updated_at,
                    created_by, last_login_at, failed_login_count, locked_until, notes
                )
                SELECT
                    user_id, username, username, email, role, password_hash, access_code_hash,
                    1, created_at, is_active, expires_at, created_at, ?,
                    created_by, last_login_at, failed_login_count, locked_until, notes
                FROM users_v1_backup;
                """,
                (now,),
            )
            raw_conn.execute(
                """
                INSERT INTO sessions (
                    session_id, token_hash, user_id, role, csrf_token,
                    issued_at, expires_at, last_seen_at, revoked_at, ip_address
                )
                SELECT
                    session_id, token_hash, user_id, role, csrf_token,
                    issued_at, expires_at, last_seen_at, revoked_at, ip_address
                FROM sessions_v1_backup;
                """
            )
            raw_conn.execute("DROP TABLE sessions_v1_backup;")
            raw_conn.execute("DROP TABLE users_v1_backup;")
            raw_conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (2, ?)",
                (now,),
            )
            raw_conn.execute("COMMIT;")
        except Exception:
            try:
                raw_conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            try:
                raw_conn.execute("PRAGMA foreign_keys=ON;")
            except sqlite3.Error:
                pass
            raw_conn.close()

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------
    def create_user(
        self,
        *,
        user_id: str,
        username: str,
        role: Role,
        full_name: str = "",
        email: str | None = None,
        date_of_birth_enc: str | None = None,
        password_hash: str | None = None,
        access_code_hash: str | None = None,
        access_code_key_id: str | None = None,
        email_verified: bool = True,
        storage_quota_bytes: int = 104857600,
        expires_at: datetime | None = None,
        created_by: str | None = None,
        notes: str = "",
    ) -> UserSummary:
        now = _now_iso()
        exp_iso = expires_at.isoformat() if expires_at else None
        ver_iso = now if email_verified else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, full_name, email, date_of_birth_enc, role,
                    password_hash, access_code_hash, access_code_key_id, email_verified, email_verified_at,
                    is_active, expires_at, storage_quota_bytes, storage_used_bytes,
                    created_at, updated_at, created_by, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    username.strip().lower(),
                    (full_name or username).strip(),
                    email.strip().lower() if email else None,
                    date_of_birth_enc,
                    role.value,
                    password_hash,
                    access_code_hash,
                    access_code_key_id,
                    1 if email_verified else 0,
                    ver_iso,
                    exp_iso,
                    storage_quota_bytes,
                    now,
                    now,
                    created_by,
                    notes,
                ),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_user_summary(row)

    def get_user_row_by_username(self, identifier: str) -> dict[str, Any] | None:
        normalized = identifier.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE (username = ? OR email = ?) AND deleted_at IS NULL",
                (normalized, normalized),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_user_row_by_email(self, email: str) -> dict[str, Any] | None:
        normalized = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ? AND deleted_at IS NULL",
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_user_row_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ? AND deleted_at IS NULL",
                (user_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_reviewer_row_by_code_key_id(self, key_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM users
                WHERE role = 'reviewer' AND access_code_key_id = ? AND access_code_hash IS NOT NULL AND deleted_at IS NULL
                """,
                (key_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_reviewer_rows_with_access_codes(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM users WHERE role = 'reviewer' AND access_code_hash IS NOT NULL AND deleted_at IS NULL"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_unverified_user(self, user_id: str) -> bool:
        """Hard-delete an unverified user and their OTP challenges (rollback on send failure or stale expiry)."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM otp_challenges WHERE user_id = ?", (user_id,))
            cur = conn.execute(
                "DELETE FROM users WHERE user_id = ? AND role = 'user' AND email_verified = 0",
                (user_id,),
            )
            return int(cur.rowcount) > 0

    def delete_otp_challenge(self, challenge_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM otp_challenges WHERE challenge_id = ?", (challenge_id,))

    def list_users(self, *, role: Role | None = None) -> list[UserSummary]:
        with self._lock, self._connect() as conn:
            if role is not None:
                rows = conn.execute(
                    "SELECT * FROM users WHERE role = ? AND deleted_at IS NULL ORDER BY created_at DESC",
                    (role.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM users WHERE deleted_at IS NULL ORDER BY created_at DESC"
                ).fetchall()
        return [self._row_to_user_summary(r) for r in rows]

    def mark_email_verified(self, user_id: str) -> UserSummary | None:
        now = _now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE users SET email_verified = 1, email_verified_at = ?, updated_at = ? WHERE user_id = ?",
                (now, now, user_id),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_user_summary(row) if row is not None else None

    def update_password_hash(self, user_id: str, password_hash: str) -> None:
        now = _now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?, failed_login_count = 0, locked_until = NULL, updated_at = ?
                WHERE user_id = ?
                """,
                (password_hash, now, user_id),
            )

    def update_storage_used(self, user_id: str, storage_used_bytes: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE users SET storage_used_bytes = ?, updated_at = ? WHERE user_id = ?",
                (max(0, int(storage_used_bytes)), _now_iso(), user_id),
            )

    def update_user_login_state(
        self,
        *,
        user_id: str,
        failed_login_count: int,
        locked_until: datetime | None,
        last_login_at: datetime | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            if last_login_at is not None:
                conn.execute(
                    """
                    UPDATE users
                    SET failed_login_count = ?, locked_until = ?, last_login_at = ?
                    WHERE user_id = ?
                    """,
                    (
                        failed_login_count,
                        locked_until.isoformat() if locked_until else None,
                        last_login_at.isoformat(),
                        user_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE users
                    SET failed_login_count = ?, locked_until = ?
                    WHERE user_id = ?
                    """,
                    (
                        failed_login_count,
                        locked_until.isoformat() if locked_until else None,
                        user_id,
                    ),
                )

    def update_user(
        self,
        *,
        user_id: str,
        role: Role | None = None,
        is_active: bool | None = None,
        expires_at: datetime | None = None,
        clear_expires_at: bool = False,
        storage_quota_bytes: int | None = None,
        notes: str | None = None,
    ) -> UserSummary | None:
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM users WHERE user_id = ? AND deleted_at IS NULL", (user_id,)).fetchone()
            if existing is None:
                return None
            new_role = existing["role"] if role is None else role.value
            new_active = existing["is_active"] if is_active is None else (1 if is_active else 0)
            if clear_expires_at:
                new_exp = None
            elif expires_at is not None:
                new_exp = expires_at.isoformat()
            else:
                new_exp = existing["expires_at"]
            new_quota = existing["storage_quota_bytes"] if storage_quota_bytes is None else int(storage_quota_bytes)
            new_notes = existing["notes"] if notes is None else notes
            conn.execute(
                """
                UPDATE users
                SET role = ?, is_active = ?, expires_at = ?, storage_quota_bytes = ?, notes = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (new_role, new_active, new_exp, new_quota, new_notes, _now_iso(), user_id),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_user_summary(row)

    def soft_delete_user(self, user_id: str) -> None:
        """Anonymize PII and mark a user account deleted while preserving anonymized audit integrity."""
        now = _now_iso()
        anon_tag = f"deleted-{user_id}"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE users
                SET username = ?, full_name = 'Deleted User', email = NULL,
                    date_of_birth_enc = NULL, password_hash = NULL, access_code_hash = NULL,
                    is_active = 0, storage_used_bytes = 0, deleted_at = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (anon_tag, now, now, user_id),
            )
            conn.execute("UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL", (now, user_id))
            conn.execute("DELETE FROM otp_challenges WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM password_reset_tokens WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM workspace_artifacts WHERE owner_id = ?", (user_id,))

    def _row_to_user_summary(self, row: sqlite3.Row) -> UserSummary:
        return UserSummary(
            user_id=row["user_id"],
            username=row["username"],
            full_name=row["full_name"] or row["username"],
            email=row["email"],
            role=Role(row["role"]),
            email_verified=bool(row["email_verified"]),
            is_active=bool(row["is_active"]),
            expires_at=_parse_dt(row["expires_at"]),
            storage_quota_bytes=int(row["storage_quota_bytes"] or 104857600),
            storage_used_bytes=int(row["storage_used_bytes"] or 0),
            created_at=_parse_dt(row["created_at"]) or datetime.now(timezone.utc),
            created_by=row["created_by"],
            last_login_at=_parse_dt(row["last_login_at"]),
            has_access_code=bool(row["access_code_hash"]),
            notes=row["notes"] or "",
        )

    # ------------------------------------------------------------------
    # OTP Challenges
    # ------------------------------------------------------------------
    def create_otp_challenge(
        self,
        *,
        challenge_id: str,
        user_id: str,
        email: str,
        purpose: str,
        code_hash: str,
        salt: str,
        expires_at: datetime,
        max_attempts: int,
        resend_available_at: datetime,
        request_ip: str | None = None,
    ) -> None:
        now = _now_iso()
        norm_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            # Invalidate any previous unconsumed challenges for the same email & purpose
            conn.execute(
                """
                UPDATE otp_challenges
                SET consumed_at = ?
                WHERE email = ? AND purpose = ? AND consumed_at IS NULL
                """,
                (now, norm_email, purpose),
            )
            conn.execute(
                """
                INSERT INTO otp_challenges (
                    challenge_id, user_id, email, purpose, code_hash, salt,
                    expires_at, attempts, max_attempts, resend_available_at,
                    created_at, request_ip
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    challenge_id,
                    user_id,
                    norm_email,
                    purpose,
                    code_hash,
                    salt,
                    expires_at.isoformat(),
                    max_attempts,
                    resend_available_at.isoformat(),
                    now,
                    request_ip,
                ),
            )

    def get_latest_otp_challenge(self, *, email: str, purpose: str) -> dict[str, Any] | None:
        norm_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM otp_challenges
                WHERE email = ? AND purpose = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (norm_email, purpose),
            ).fetchone()
        return dict(row) if row is not None else None

    def count_recent_otp_sends(self, *, email: str, purpose: str, window_minutes: int = 60) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=window_minutes)).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM otp_challenges
                WHERE email = ? AND purpose = ? AND created_at >= ?
                """,
                (email.strip().lower(), purpose, cutoff),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def increment_otp_attempts(self, challenge_id: str) -> int:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE otp_challenges SET attempts = attempts + 1 WHERE challenge_id = ?",
                (challenge_id,),
            )
            row = conn.execute("SELECT attempts FROM otp_challenges WHERE challenge_id = ?", (challenge_id,)).fetchone()
        return int(row["attempts"]) if row is not None else 0

    def consume_otp_challenge(self, challenge_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE otp_challenges SET consumed_at = ? WHERE challenge_id = ?",
                (_now_iso(), challenge_id),
            )

    # ------------------------------------------------------------------
    # Single-Use Password Reset Link Tokens
    # ------------------------------------------------------------------
    def create_password_reset_token(
        self,
        *,
        token_id: str,
        user_id: str,
        email: str,
        token_hash: str,
        expires_at: datetime,
        resend_available_at: datetime,
        request_ip: str | None = None,
    ) -> None:
        now = _now_iso()
        norm_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE password_reset_tokens
                SET consumed_at = ?
                WHERE (user_id = ? OR email = ?) AND consumed_at IS NULL
                """,
                (now, user_id, norm_email),
            )
            conn.execute(
                """
                INSERT INTO password_reset_tokens (
                    token_id, user_id, email, token_hash, expires_at,
                    resend_available_at, created_at, request_ip
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token_id,
                    user_id,
                    norm_email,
                    token_hash,
                    expires_at.isoformat(),
                    resend_available_at.isoformat(),
                    now,
                    request_ip,
                ),
            )

    def get_latest_password_reset_token(self, *, email: str) -> dict[str, Any] | None:
        norm_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM password_reset_tokens
                WHERE email = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (norm_email,),
            ).fetchone()
        return dict(row) if row is not None else None

    def count_recent_password_reset_requests(self, *, email: str, window_minutes: int = 60) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=window_minutes)).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM password_reset_tokens
                WHERE email = ? AND created_at >= ?
                """,
                (email.strip().lower(), cutoff),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_password_reset_token_by_hash(self, token_hash: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM password_reset_tokens WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
        return dict(row) if row is not None else None

    def consume_password_reset_token(
        self,
        token_id: str,
        *,
        require_unexpired: bool = False,
    ) -> bool:
        """Atomically mark a password reset token consumed; returns True iff this call claimed an unconsumed token."""
        now = _now_iso()
        with self._lock, self._connect() as conn:
            if require_unexpired:
                cur = conn.execute(
                    """
                    UPDATE password_reset_tokens
                    SET consumed_at = ?
                    WHERE token_id = ? AND consumed_at IS NULL AND expires_at > ?
                    """,
                    (now, token_id, now),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE password_reset_tokens
                    SET consumed_at = ?
                    WHERE token_id = ? AND consumed_at IS NULL
                    """,
                    (now, token_id),
                )
            return int(cur.rowcount) == 1

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    def create_session(
        self,
        *,
        session_id: str,
        token_hash: str,
        user_id: str,
        role: Role,
        csrf_token: str,
        expires_at: datetime,
        ip_address: str | None = None,
        device_label: str | None = None,
    ) -> None:
        now = _now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, token_hash, user_id, role, csrf_token,
                    issued_at, expires_at, last_seen_at, ip_address, device_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    token_hash,
                    user_id,
                    role.value,
                    csrf_token,
                    now,
                    expires_at.isoformat(),
                    now,
                    ip_address,
                    device_label,
                ),
            )

    def get_active_session_by_token_hash(self, token_hash: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, u.username, u.full_name, u.email, u.email_verified,
                       u.is_active AS user_is_active, u.expires_at AS user_expires_at,
                       u.deleted_at AS user_deleted_at
                FROM sessions s
                JOIN users u ON u.user_id = s.user_id
                WHERE s.token_hash = ? AND s.revoked_at IS NULL
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            now = datetime.now(timezone.utc)
            sess_exp = _parse_dt(row["expires_at"])
            user_exp = _parse_dt(row["user_expires_at"])
            if (
                not row["user_is_active"]
                or row["user_deleted_at"] is not None
                or (sess_exp and sess_exp <= now)
                or (user_exp and user_exp <= now)
            ):
                conn.execute("UPDATE sessions SET revoked_at = ? WHERE session_id = ?", (_now_iso(), row["session_id"]))
                return None
            conn.execute("UPDATE sessions SET last_seen_at = ? WHERE session_id = ?", (_now_iso(), row["session_id"]))
            return dict(row)

    def list_user_sessions(self, *, user_id: str, current_session_id: str | None = None) -> list[SessionSummary]:
        now_iso = _now_iso()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM sessions
                WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ?
                ORDER BY issued_at DESC
                """,
                (user_id, now_iso),
            ).fetchall()
        return [
            SessionSummary(
                session_id=r["session_id"],
                issued_at=_parse_dt(r["issued_at"]) or datetime.now(timezone.utc),
                expires_at=_parse_dt(r["expires_at"]) or datetime.now(timezone.utc),
                last_seen_at=_parse_dt(r["last_seen_at"]) or datetime.now(timezone.utc),
                device_label=r["device_label"],
                is_current=r["session_id"] == current_session_id,
            )
            for r in rows
        ]

    def revoke_session(self, session_id: str, *, owner_user_id: str | None = None) -> bool:
        with self._lock, self._connect() as conn:
            if owner_user_id is not None:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE session_id = ? AND user_id = ? AND revoked_at IS NULL",
                    (_now_iso(), session_id, owner_user_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                    (_now_iso(), session_id),
                )
            return int(cur.rowcount) > 0

    def revoke_user_sessions(self, user_id: str, *, except_session_id: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if except_session_id:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND session_id != ? AND revoked_at IS NULL",
                    (_now_iso(), user_id, except_session_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (_now_iso(), user_id),
                )
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Compute Usage Ledger
    # ------------------------------------------------------------------
    def record_compute_usage(
        self,
        *,
        usage_id: str,
        user_id: str,
        workspace_id: str,
        operation: str,
        duration_ms: float = 0.0,
        status_label: str = "ok",
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO compute_usage_ledger (usage_id, user_id, workspace_id, operation, duration_ms, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (usage_id, user_id, workspace_id, operation, duration_ms, status_label, _now_iso()),
            )

    def count_recent_compute_runs(self, *, user_id: str, window_minutes: int = 60) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=window_minutes)).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM compute_usage_ledger WHERE user_id = ? AND created_at >= ?",
                (user_id, cutoff),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    # ------------------------------------------------------------------
    # Artifact Visibility
    # ------------------------------------------------------------------
    def get_visibility(self, artifact_type: str, artifact_id: str) -> VisibilityRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM artifact_visibility WHERE artifact_type = ? AND artifact_id = ?",
                (artifact_type, artifact_id),
            ).fetchone()
        return self._row_to_visibility(row) if row is not None else None

    def upsert_visibility(
        self,
        *,
        artifact_type: str,
        artifact_id: str,
        visibility: Visibility,
        owner_id: str | None = None,
        allow_raw_preview: bool = False,
        published_by: str | None = None,
        notes: str = "",
    ) -> VisibilityRecord:
        now = _now_iso()
        pub_at = now if visibility in (Visibility.PUBLISHED_PUBLIC, Visibility.REVIEWER_DEMO) else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO artifact_visibility (
                    artifact_type, artifact_id, visibility, owner_id, allow_raw_preview,
                    published_by, published_at, updated_at, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_type, artifact_id) DO UPDATE SET
                    visibility = excluded.visibility,
                    owner_id = COALESCE(excluded.owner_id, artifact_visibility.owner_id),
                    allow_raw_preview = excluded.allow_raw_preview,
                    published_by = excluded.published_by,
                    published_at = COALESCE(excluded.published_at, artifact_visibility.published_at),
                    updated_at = excluded.updated_at,
                    notes = excluded.notes
                """,
                (
                    artifact_type,
                    artifact_id,
                    visibility.value,
                    owner_id,
                    1 if allow_raw_preview else 0,
                    published_by,
                    pub_at,
                    now,
                    notes,
                ),
            )
            row = conn.execute(
                "SELECT * FROM artifact_visibility WHERE artifact_type = ? AND artifact_id = ?",
                (artifact_type, artifact_id),
            ).fetchone()
        return self._row_to_visibility(row)

    def list_visibility(
        self,
        *,
        artifact_type: str | None = None,
        visibility: Visibility | None = None,
        owner_id: str | None = None,
    ) -> list[VisibilityRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if artifact_type is not None:
            clauses.append("artifact_type = ?")
            params.append(artifact_type)
        if visibility is not None:
            clauses.append("visibility = ?")
            params.append(visibility.value)
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(owner_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM artifact_visibility {where} ORDER BY updated_at DESC",
                tuple(params),
            ).fetchall()
        return [self._row_to_visibility(r) for r in rows]

    def delete_visibility_by_owner(self, owner_id: str) -> list[tuple[str, str]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT artifact_type, artifact_id FROM artifact_visibility WHERE owner_id = ? AND visibility = 'reviewer_sandbox'",
                (owner_id,),
            ).fetchall()
            conn.execute(
                "DELETE FROM artifact_visibility WHERE owner_id = ? AND visibility = 'reviewer_sandbox'",
                (owner_id,),
            )
        return [(r["artifact_type"], r["artifact_id"]) for r in rows]

    def _row_to_visibility(self, row: sqlite3.Row) -> VisibilityRecord:
        return VisibilityRecord(
            artifact_type=row["artifact_type"],
            artifact_id=row["artifact_id"],
            visibility=Visibility(row["visibility"]),
            owner_id=row["owner_id"],
            allow_raw_preview=bool(row["allow_raw_preview"]),
            published_by=row["published_by"],
            published_at=_parse_dt(row["published_at"]),
            updated_at=_parse_dt(row["updated_at"]) or datetime.now(timezone.utc),
            notes=row["notes"] or "",
        )

    # ------------------------------------------------------------------
    # Audit Events
    # ------------------------------------------------------------------
    def record_audit_event(
        self,
        *,
        event_id: str,
        request_id: str | None,
        actor_id: str | None,
        actor_role: str,
        action: str,
        resource_type: str | None = None,
        resource_id: str | None = None,
        status_code: int | None = None,
        client_ip: str | None = None,
        outcome: str = "allowed",
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, timestamp, request_id, actor_id, actor_role, action,
                    resource_type, resource_id, status_code, client_ip, outcome, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    _now_iso(),
                    request_id,
                    actor_id,
                    actor_role,
                    action,
                    resource_type,
                    resource_id,
                    status_code,
                    client_ip,
                    outcome,
                    json.dumps(details or {}, default=str),
                ),
            )

    def list_audit_events(self, *, limit: int = 100, offset: int = 0) -> list[AuditEventRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        out: list[AuditEventRecord] = []
        for r in rows:
            try:
                details = json.loads(r["details_json"]) if r["details_json"] else {}
            except Exception:
                details = {}
            out.append(
                AuditEventRecord(
                    event_id=r["event_id"],
                    timestamp=_parse_dt(r["timestamp"]) or datetime.now(timezone.utc),
                    request_id=r["request_id"],
                    actor_id=r["actor_id"],
                    actor_role=r["actor_role"],
                    action=r["action"],
                    resource_type=r["resource_type"],
                    resource_id=r["resource_id"],
                    status_code=r["status_code"],
                    client_ip=r["client_ip"],
                    outcome=r["outcome"],
                    details=details,
                )
            )
        return out

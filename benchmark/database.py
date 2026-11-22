"""SQLite storage for AI reviewer benchmark experiments."""

import sqlite3
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS benchmark_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    protocol_version TEXT NOT NULL DEFAULT '1',
    status TEXT NOT NULL DEFAULT 'planned'
        CHECK (status IN ('planned', 'running', 'completed', 'failed')),
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    run_id INTEGER NOT NULL,
    provider TEXT NOT NULL,
    case_id TEXT NOT NULL,
    context_condition TEXT NOT NULL DEFAULT 'code_only',

    base_commit TEXT,
    head_commit TEXT,

    attempt_kind TEXT NOT NULL DEFAULT 'initial'
        CHECK (attempt_kind IN ('initial', 'retry', 'repeat')),

    parent_attempt_id INTEGER,

    idempotency_key TEXT NOT NULL,

    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (
            status IN (
                'queued',
                'running',
                'completed',
                'failed',
                'interrupted',
                'quota_limited',
                'unattempted'
            )
        ),

    trigger_type TEXT,
    model TEXT,
    plan TEXT,
    settings_json TEXT NOT NULL DEFAULT '{}',
    result_metadata_json TEXT NOT NULL DEFAULT '{}',

    worker_id TEXT,
    lease_generation INTEGER NOT NULL DEFAULT 0,
    lease_expires_at TEXT,

    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    started_at TEXT,
    finished_at TEXT,

    raw_review TEXT,
    error_message TEXT,
    external_review_url TEXT,

    FOREIGN KEY (run_id)
        REFERENCES benchmark_runs(id)
        ON DELETE RESTRICT,

    FOREIGN KEY (parent_attempt_id)
        REFERENCES benchmark_attempts(id)
        ON DELETE RESTRICT,

    UNIQUE (run_id, idempotency_key),

    CHECK (
        (attempt_kind = 'initial' AND parent_attempt_id IS NULL)
        OR
        (attempt_kind IN ('retry', 'repeat') AND parent_attempt_id IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_attempts_run_provider_case
    ON benchmark_attempts(run_id, provider, case_id);

CREATE INDEX IF NOT EXISTS idx_attempts_status
    ON benchmark_attempts(status);

CREATE INDEX IF NOT EXISTS idx_attempts_parent
    ON benchmark_attempts(parent_attempt_id);
"""


def connect_database(path="benchmark.sqlite3"):
    """Open a SQLite database and enable foreign-key checks."""

    path = str(path)

    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")

    return connection


def initialize_database(connection):
    """Create benchmark tables and safely migrate existing databases."""

    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            protocol_version TEXT NOT NULL DEFAULT '1',
            status TEXT NOT NULL DEFAULT 'planned',
            config_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            notes TEXT
        );
        """)

        runs_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(benchmark_runs)"
            ).fetchall()
        }

        required_runs_columns = {
            "protocol_version": "TEXT NOT NULL DEFAULT '1'",
            "status": "TEXT NOT NULL DEFAULT 'planned'",
            "config_json": "TEXT NOT NULL DEFAULT '{}'",
            "created_at": "TEXT NOT NULL DEFAULT ''",
            "notes": "TEXT",
        }

        for col_name, col_def in required_runs_columns.items():
            if col_name not in runs_columns:
                connection.execute(
                    f"ALTER TABLE benchmark_runs ADD COLUMN {col_name} {col_def}"
                )

        connection.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            provider TEXT NOT NULL,
            case_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            UNIQUE (run_id, idempotency_key)
        );
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(benchmark_attempts)"
            ).fetchall()
        }

        required_columns = {
            "context_condition": "TEXT NOT NULL DEFAULT 'code_only'",
            "base_commit": "TEXT",
            "head_commit": "TEXT",
            "attempt_kind": "TEXT NOT NULL DEFAULT 'initial'",
            "parent_attempt_id": "INTEGER",
            "status": "TEXT NOT NULL DEFAULT 'queued'",
            "trigger_type": "TEXT",
            "model": "TEXT",
            "plan": "TEXT",
            "settings_json": "TEXT NOT NULL DEFAULT '{}'",
            "result_metadata_json": "TEXT NOT NULL DEFAULT '{}'",
            "worker_id": "TEXT",
            "lease_generation": "INTEGER NOT NULL DEFAULT 0",
            "lease_expires_at": "TEXT",
            "created_at": "TEXT NOT NULL DEFAULT ''",
            "started_at": "TEXT",
            "finished_at": "TEXT",
            "raw_review": "TEXT",
            "error_message": "TEXT",
            "external_review_url": "TEXT",
        }

        for col_name, col_def in required_columns.items():
            if col_name not in columns:
                connection.execute(
                    f"ALTER TABLE benchmark_attempts ADD COLUMN {col_name} {col_def}"
                )

        connection.executescript(SCHEMA)

        # Check for existing duplicate (run_id, idempotency_key) groups before creating unique index
        duplicates = connection.execute(
            """
            SELECT run_id, idempotency_key, COUNT(*) as cnt
            FROM benchmark_attempts
            GROUP BY run_id, idempotency_key
            HAVING cnt > 1
            """
        ).fetchall()

        if duplicates:
            conflict_info = ", ".join(
                f"(run_id={d['run_id']}, idempotency_key='{d['idempotency_key']}', count={d['cnt']})"
                for d in duplicates
            )
            raise ValueError(
                "Cannot apply unique constraint on benchmark_attempts(run_id, idempotency_key): "
                f"pre-existing duplicate records found: {conflict_info}"
            )

        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_attempts_run_idempotency
            ON benchmark_attempts(run_id, idempotency_key)
            """
        )

        # Handle legacy running attempts with NULL lease expiration: assign a 5-minute grace period
        connection.execute(
            """
            UPDATE benchmark_attempts
            SET lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+300 seconds'),
                lease_generation = CASE WHEN lease_generation = 0 THEN 1 ELSE lease_generation END
            WHERE status = 'running'
              AND lease_expires_at IS NULL
            """
        )

        connection.commit()
    except Exception:
        connection.rollback()
        raise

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

    connection.executescript(SCHEMA)

    connection.execute("BEGIN IMMEDIATE")
    try:
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(benchmark_attempts)"
            ).fetchall()
        }

        if "result_metadata_json" not in columns:
            connection.execute(
                """
                ALTER TABLE benchmark_attempts
                ADD COLUMN result_metadata_json TEXT NOT NULL DEFAULT '{}'
                """
            )

        connection.commit()
    except Exception:
        connection.rollback()
        raise
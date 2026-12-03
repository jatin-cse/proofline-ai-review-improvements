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
    attempt_uuid TEXT,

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
            "attempt_uuid": "TEXT",
        }

        for col_name, col_def in required_columns.items():
            if col_name not in columns:
                connection.execute(
                    f"ALTER TABLE benchmark_attempts ADD COLUMN {col_name} {col_def}"
                )

        # Check if benchmark_attempts lacks foreign keys and perform safe table reconstruction
        att_exists = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='benchmark_attempts'"
        ).fetchone()
        if att_exists:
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

            fk_list = connection.execute("PRAGMA foreign_key_list(benchmark_attempts)").fetchall()
            has_run_fk = any(fk["table"] == "benchmark_runs" for fk in fk_list)
            has_parent_fk = any(fk["table"] == "benchmark_attempts" for fk in fk_list)

            table_sql = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='benchmark_attempts'"
            ).fetchone()
            table_ddl = table_sql["sql"] if table_sql and table_sql["sql"] else ""

            has_attempt_kind_check = "attempt_kind" in table_ddl and "CHECK" in table_ddl and "initial" in table_ddl
            has_status_check = "status" in table_ddl and "CHECK" in table_ddl and "queued" in table_ddl

            needs_reconstruction = (
                not has_run_fk
                or not has_parent_fk
                or not has_attempt_kind_check
                or not has_status_check
            )

            if needs_reconstruction:
                orphans = connection.execute(
                    "SELECT COUNT(*) FROM benchmark_attempts WHERE run_id NOT IN (SELECT id FROM benchmark_runs)"
                ).fetchone()[0]
                if orphans > 0:
                    raise ValueError(
                        f"Cannot migrate legacy benchmark_attempts: {orphans} orphan row(s) found without matching benchmark_runs."
                    )
                parent_orphans = connection.execute(
                    "SELECT COUNT(*) FROM benchmark_attempts WHERE parent_attempt_id IS NOT NULL AND parent_attempt_id NOT IN (SELECT id FROM benchmark_attempts)"
                ).fetchone()[0]
                if parent_orphans > 0:
                    raise ValueError(
                        f"Cannot migrate legacy benchmark_attempts: {parent_orphans} orphan row(s) found without matching parent attempts."
                    )

                connection.execute("""
                    CREATE TABLE benchmark_attempts_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id INTEGER NOT NULL,
                        provider TEXT NOT NULL,
                        case_id TEXT NOT NULL,
                        context_condition TEXT NOT NULL DEFAULT 'code_only',
                        base_commit TEXT,
                        head_commit TEXT,
                        attempt_kind TEXT NOT NULL DEFAULT 'initial' CHECK (attempt_kind IN ('initial', 'retry', 'repeat')),
                        parent_attempt_id INTEGER,
                        idempotency_key TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'queued' CHECK (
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
                        attempt_uuid TEXT,
                        FOREIGN KEY (run_id)
                            REFERENCES benchmark_runs(id)
                            ON DELETE RESTRICT,
                        FOREIGN KEY (parent_attempt_id)
                            REFERENCES benchmark_attempts_new(id)
                            ON DELETE RESTRICT,
                        UNIQUE (run_id, idempotency_key),
                        CHECK (
                            (attempt_kind = 'initial' AND parent_attempt_id IS NULL)
                            OR
                            (attempt_kind IN ('retry', 'repeat') AND parent_attempt_id IS NOT NULL)
                        )
                    );
                """)
                cols = [row["name"] for row in connection.execute("PRAGMA table_info(benchmark_attempts)").fetchall()]
                existing_cols_set = set(cols)
                new_table_cols = [
                    "id", "run_id", "provider", "case_id", "context_condition",
                    "base_commit", "head_commit", "attempt_kind", "parent_attempt_id",
                    "idempotency_key", "status", "trigger_type", "model", "plan",
                    "settings_json", "result_metadata_json", "worker_id",
                    "lease_generation", "lease_expires_at", "created_at",
                    "started_at", "finished_at", "raw_review", "error_message",
                    "external_review_url", "attempt_uuid"
                ]
                transfer_cols = [c for c in new_table_cols if c in existing_cols_set]
                transfer_cols_str = ", ".join(transfer_cols)
                connection.execute(
                    f"INSERT INTO benchmark_attempts_new ({transfer_cols_str}) SELECT {transfer_cols_str} FROM benchmark_attempts"
                )
                connection.execute("DROP TABLE benchmark_attempts")
                connection.execute("ALTER TABLE benchmark_attempts_new RENAME TO benchmark_attempts")

        statements = []
        current_stmt = []
        for line in SCHEMA.splitlines():
            stripped = line.strip()
            if stripped.startswith("--") or not stripped:
                continue
            current_stmt.append(line)
            stmt_candidate = "\n".join(current_stmt)
            if sqlite3.complete_statement(stmt_candidate):
                statements.append(stmt_candidate)
                current_stmt = []
        if current_stmt:
            stmt_candidate = "\n".join(current_stmt).strip()
            if stmt_candidate:
                statements.append(stmt_candidate)

        for stmt in statements:
            connection.execute(stmt)

        fk_violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            raise ValueError(f"Foreign key check failed after migration: {fk_violations}")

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

        connection.commit()
    except Exception:
        connection.rollback()
        raise

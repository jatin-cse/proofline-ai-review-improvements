"""Operations for tracking AI reviewer benchmark runs and attempts."""

import json
import sqlite3


ALLOWED_TRANSITIONS = {
    "queued": {"running", "failed", "quota_limited", "unattempted"},
    "running": {"completed", "failed", "interrupted", "quota_limited"},
    "interrupted": {"running", "failed", "quota_limited"},
}


def create_run(connection, name, config=None, notes=None):
    """Create a benchmark experiment and return its ID."""

    if not name or not name.strip():
        raise ValueError("Run name cannot be empty.")

    config_json = json.dumps(config or {}, sort_keys=True)

    cursor = connection.execute(
        """
        INSERT INTO benchmark_runs (name, config_json, notes)
        VALUES (?, ?, ?)
        """,
        (name.strip(), config_json, notes),
    )
    connection.commit()
    return cursor.lastrowid


def get_run(connection, run_id):
    """Retrieve one benchmark experiment."""

    return connection.execute(
        "SELECT * FROM benchmark_runs WHERE id = ?",
        (run_id,),
    ).fetchone()


def create_attempt(
    connection,
    run_id,
    provider,
    case_id,
    idempotency_key,
    context_condition="code_only",
    base_commit=None,
    head_commit=None,
    attempt_kind="initial",
    parent_attempt_id=None,
    trigger_type=None,
    model=None,
    plan=None,
    settings=None,
):
    """
    Register a reviewer attempt.

    Repeated delivery of the same idempotency key returns the existing
    attempt instead of creating a duplicate.
    """

    provider = provider.strip() if isinstance(provider, str) else provider
    case_id = case_id.strip() if isinstance(case_id, str) else case_id
    idempotency_key = (
        idempotency_key.strip()
        if isinstance(idempotency_key, str)
        else idempotency_key
    )

    if attempt_kind not in ("initial", "retry", "repeat"):
        raise ValueError("Invalid attempt kind.")

    if attempt_kind == "initial" and parent_attempt_id is not None:
        raise ValueError("Initial attempts cannot have a parent.")

    if attempt_kind in ("retry", "repeat") and parent_attempt_id is None:
        raise ValueError("Retries and repeats require a parent attempt.")

    if not provider or not provider.strip():
        raise ValueError("Provider cannot be empty.")

    if not case_id or not case_id.strip():
        raise ValueError("Case ID cannot be empty.")

    if not idempotency_key or not idempotency_key.strip():
        raise ValueError("Idempotency key cannot be empty.")

    settings_json = json.dumps(settings or {}, sort_keys=True)

    try:
        with connection:
            if parent_attempt_id is not None:
                parent = connection.execute(
                    """
                    SELECT run_id, provider, case_id, context_condition
                    FROM benchmark_attempts
                    WHERE id = ?
                    """,
                    (parent_attempt_id,),
                ).fetchone()

                if parent is None:
                    raise ValueError("Parent attempt does not exist.")

                if (
                    parent["run_id"] != run_id
                    or parent["provider"] != provider
                    or parent["case_id"] != case_id
                    or parent["context_condition"] != context_condition
                ):
                    raise ValueError(
                        "Parent must belong to the same run, provider, "
                        "case, and context condition."
                    )

            cursor = connection.execute(
                """
                INSERT INTO benchmark_attempts (
                    run_id, provider, case_id, context_condition,
                    base_commit, head_commit, attempt_kind,
                    parent_attempt_id, idempotency_key, trigger_type,
                    model, plan, settings_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, provider, case_id,
                    context_condition, base_commit, head_commit,
                    attempt_kind, parent_attempt_id,
                    idempotency_key, trigger_type,
                    model, plan, settings_json,
                ),
            )
            return cursor.lastrowid

    except sqlite3.IntegrityError:
        # A duplicate key means the same trigger was already processed.
        existing = connection.execute(
            """
            SELECT id, provider, case_id, context_condition, base_commit, head_commit
            FROM benchmark_attempts
            WHERE run_id = ? AND idempotency_key = ?
            """,
            (run_id, idempotency_key),
        ).fetchone()

        if existing is not None:
            if (
                existing["provider"] != provider
                or existing["case_id"] != case_id
                or existing["context_condition"] != context_condition
                or existing["base_commit"] != base_commit
                or existing["head_commit"] != head_commit
            ):
                raise ValueError(
                    "Idempotency key collision with differing parameters "
                    "(provider, case_id, context_condition, base_commit, or head_commit)."
                )
            return existing["id"]

        raise


def get_attempt(connection, attempt_id):
    """Retrieve one reviewer attempt."""

    return connection.execute(
        "SELECT * FROM benchmark_attempts WHERE id = ?",
        (attempt_id,),
    ).fetchone()


def update_attempt_status(
    connection,
    attempt_id,
    new_status,
    raw_review=None,
    error_message=None,
    external_review_url=None,
):
    """Change an attempt's status without overwriting an existing review."""

    if new_status not in {
        "queued", "running", "completed", "failed",
        "interrupted", "quota_limited", "unattempted"
    }:
        raise ValueError("Invalid attempt status.")

    connection.execute("BEGIN IMMEDIATE")
    try:
        attempt = connection.execute(
            "SELECT status FROM benchmark_attempts WHERE id = ?",
            (attempt_id,),
        ).fetchone()

        if attempt is None:
            raise ValueError("Attempt does not exist.")

        old_status = attempt["status"]

        if new_status != old_status:
            allowed = ALLOWED_TRANSITIONS.get(old_status, set())
            if new_status not in allowed:
                raise ValueError(
                    f"Cannot change attempt status from "
                    f"{old_status} to {new_status}."
                )

        if new_status == "running":
            connection.execute(
                """
                UPDATE benchmark_attempts
                SET status = ?,
                    started_at = COALESCE(started_at,
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    finished_at = NULL
                WHERE id = ?
                """,
                (new_status, attempt_id),
            )

        elif new_status in {
            "completed", "failed", "interrupted",
            "quota_limited", "unattempted"
        }:
            connection.execute(
                """
                UPDATE benchmark_attempts
                SET status = ?,
                    finished_at = COALESCE(finished_at,
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    raw_review = COALESCE(raw_review, ?),
                    error_message = COALESCE(?, error_message),
                    external_review_url = COALESCE(?, external_review_url)
                WHERE id = ?
                """,
                (
                    new_status, raw_review, error_message,
                    external_review_url, attempt_id,
                ),
            )

        else:
            connection.execute(
                "UPDATE benchmark_attempts SET status = ? WHERE id = ?",
                (new_status, attempt_id),
            )

        connection.commit()
    except Exception:
        connection.rollback()
        raise


def mark_interrupted_attempts(connection, run_id):
    """Mark attempts left running after an interruption."""

    with connection:
        cursor = connection.execute(
            """
            UPDATE benchmark_attempts
            SET status = 'interrupted',
                finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            WHERE run_id = ? AND status = 'running'
            """,
            (run_id,),
        )
        return cursor.rowcount


def get_run_attempts(connection, run_id):
    """List all attempts belonging to a benchmark run."""

    return connection.execute(
        """
        SELECT *
        FROM benchmark_attempts
        WHERE run_id = ?
        ORDER BY id
        """,
        (run_id,),
    ).fetchall()

def get_coverage(connection, run_id):
    """
    Return reviewer coverage grouped by provider and case.

    Each row reports actual attempt counts by outcome.
    """

    return connection.execute(
        """
        SELECT
            provider,
            case_id,
            COUNT(*) AS total_attempts,

            SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END)
                AS completed,

            SUM(CASE WHEN status = 'quota_limited' THEN 1 ELSE 0 END)
                AS quota_limited,

            SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)
                AS failed,

            SUM(CASE WHEN status = 'interrupted' THEN 1 ELSE 0 END)
                AS interrupted,

            SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END)
                AS running,

            SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END)
                AS queued,

            SUM(CASE WHEN status = 'unattempted' THEN 1 ELSE 0 END)
                AS unattempted

        FROM benchmark_attempts
        WHERE run_id = ?
        GROUP BY provider, case_id
        ORDER BY provider, case_id
        """,
        (run_id,),
    ).fetchall()

def get_coverage_matrix(connection, run_id):
    """
    Show all eight benchmark cases for every provider in a run.

    Cases without attempts are explicitly marked as not started.
    """

    providers = connection.execute(
        """
        SELECT DISTINCT provider
        FROM benchmark_attempts
        WHERE run_id = ?
        ORDER BY provider
        """,
        (run_id,),
    ).fetchall()

    cases = [f"{number:02d}" for number in range(1, 9)]

    matrix = []

    for provider_row in providers:
        provider = provider_row["provider"]

        for case_id in cases:
            rows = connection.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM benchmark_attempts
                WHERE run_id = ?
                  AND provider = ?
                  AND case_id = ?
                GROUP BY status
                """,
                (run_id, provider, case_id),
            ).fetchall()

            counts = {row["status"]: row["count"] for row in rows}
            total = sum(counts.values())
            attempted = total - counts.get("unattempted", 0)

            matrix.append({
                "provider": provider,
                "case_id": case_id,
                "total_attempts": total,
                "completed": counts.get("completed", 0),
                "failed": counts.get("failed", 0),
                "quota_limited": counts.get("quota_limited", 0),
                "interrupted": counts.get("interrupted", 0),
                "running": counts.get("running", 0),
                "queued": counts.get("queued", 0),
                "unattempted": counts.get("unattempted", 0),
                "not_started": attempted == 0,
            })

    return matrix

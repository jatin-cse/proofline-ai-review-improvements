"""Operations for tracking AI reviewer benchmark runs and attempts."""

import json
import sqlite3
import uuid

from benchmark.reviewer import json_default


ALLOWED_TRANSITIONS = {
    "queued": {"running", "failed", "quota_limited", "unattempted"},
    "running": {"completed", "failed", "interrupted", "quota_limited"},
    "interrupted": {"running", "failed", "quota_limited"},
}


def _norm_param(val):
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    return val


def create_run(connection, name, config=None, notes=None):
    """Create a benchmark experiment and return its ID."""

    if not name or not name.strip():
        raise ValueError("Run name cannot be empty.")

    config_json = json.dumps(config or {}, sort_keys=True, default=json_default)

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


def update_run_status(connection, run_id, status):
    """Update a benchmark run's status after verifying its existence."""
    allowed_statuses = {"planned", "running", "completed", "failed"}
    if status not in allowed_statuses:
        raise ValueError(f"Invalid run status: '{status}'. Must be one of {allowed_statuses}")

    connection.execute("BEGIN IMMEDIATE")
    try:
        run = connection.execute(
            "SELECT id FROM benchmark_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if run is None:
            connection.commit()
            raise ValueError(f"Benchmark run {run_id} does not exist.")

        connection.execute(
            "UPDATE benchmark_runs SET status = ? WHERE id = ?",
            (status, run_id),
        )
        connection.commit()
        return True
    except Exception:
        connection.rollback()
        raise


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

    settings = dict(settings or {})
    if model is not None:
        settings["_requested_model"] = model
    if plan is not None:
        settings["_requested_plan"] = plan

    settings_json = json.dumps(settings, sort_keys=True, default=json_default)

    try:
        in_existing_transaction = connection.in_transaction
        if not in_existing_transaction:
            connection.execute("BEGIN IMMEDIATE")
        try:
            run_row = connection.execute(
                "SELECT config_json FROM benchmark_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if run_row is not None:
                try:
                    run_config = json.loads(run_row["config_json"] or "{}")
                except Exception:
                    run_config = {}
                run_condition = run_config.get("context_condition")
                if run_condition is not None and run_condition != context_condition:
                    if not in_existing_transaction:
                        connection.rollback()
                    raise ValueError(
                        f"Attempt context condition '{context_condition}' conflicts with run configuration context condition '{run_condition}'."
                    )

            existing_condition_row = connection.execute(
                "SELECT context_condition FROM benchmark_attempts WHERE run_id = ? LIMIT 1",
                (run_id,),
            ).fetchone()
            if existing_condition_row is not None:
                established_condition = existing_condition_row["context_condition"]
                if established_condition != context_condition:
                    if not in_existing_transaction:
                        connection.rollback()
                    raise ValueError(
                        f"Attempt context condition '{context_condition}' conflicts with established run context condition '{established_condition}'."
                    )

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
                    if not in_existing_transaction:
                        connection.rollback()
                    raise ValueError("Parent attempt does not exist.")

                if (
                    parent["run_id"] != run_id
                    or parent["provider"] != provider
                    or parent["case_id"] != case_id
                    or parent["context_condition"] != context_condition
                ):
                    if not in_existing_transaction:
                        connection.rollback()
                    raise ValueError(
                        "Parent must belong to the same run, provider, "
                        "case, and context condition."
                    )

            attempt_uuid = str(uuid.uuid4())
            cursor = connection.execute(
                """
                INSERT INTO benchmark_attempts (
                    run_id, provider, case_id, context_condition,
                    base_commit, head_commit, attempt_kind,
                    parent_attempt_id, idempotency_key, trigger_type,
                    model, plan, settings_json, attempt_uuid
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, provider, case_id,
                    context_condition, base_commit, head_commit,
                    attempt_kind, parent_attempt_id,
                    idempotency_key, trigger_type,
                    model, plan, settings_json, attempt_uuid,
                ),
            )
            if not in_existing_transaction:
                connection.commit()
            return cursor.lastrowid
        except Exception:
            if not in_existing_transaction:
                connection.rollback()
            raise

    except sqlite3.IntegrityError:
        if not connection.in_transaction:
            try:
                connection.rollback()
            except Exception:
                pass
        # A duplicate key means the same trigger was already processed.
        existing = connection.execute(
            """
            SELECT id, provider, case_id, context_condition, base_commit, head_commit,
                   attempt_kind, parent_attempt_id, trigger_type, model, plan, settings_json, attempt_uuid
            FROM benchmark_attempts
            WHERE run_id = ? AND idempotency_key = ?
            """,
            (run_id, idempotency_key),
        ).fetchone()

        if existing is not None:
            try:
                existing_settings = json.loads(existing["settings_json"] or "{}")
            except Exception:
                existing_settings = {}
            try:
                new_settings = json.loads(settings_json or "{}")
            except Exception:
                new_settings = {}

            req_existing_model = existing_settings.get("_requested_model")
            req_existing_plan = existing_settings.get("_requested_plan")

            existing_settings.pop("_requested_model", None)
            existing_settings.pop("_requested_plan", None)
            new_settings.pop("_requested_model", None)
            new_settings.pop("_requested_plan", None)

            norm_existing_settings = json.dumps(existing_settings, sort_keys=True, default=json_default)
            norm_new_settings = json.dumps(new_settings, sort_keys=True, default=json_default)

            if (
                _norm_param(existing["provider"]) != _norm_param(provider)
                or _norm_param(existing["case_id"]) != _norm_param(case_id)
                or _norm_param(existing["context_condition"]) != _norm_param(context_condition)
                or _norm_param(existing["base_commit"]) != _norm_param(base_commit)
                or _norm_param(existing["head_commit"]) != _norm_param(head_commit)
                or existing["attempt_kind"] != attempt_kind
                or existing["parent_attempt_id"] != parent_attempt_id
                or _norm_param(existing["trigger_type"]) != _norm_param(trigger_type)
                or _norm_param(req_existing_model) != _norm_param(model)
                or _norm_param(req_existing_plan) != _norm_param(plan)
                or norm_existing_settings != norm_new_settings
            ):
                raise ValueError(
                    "Idempotency key collision with differing execution parameters "
                    "(provider, case_id, context_condition, base_commit, head_commit, "
                    "attempt_kind, parent_attempt_id, trigger_type, model, plan, or settings)."
                )
            return existing["id"]

        raise


def get_attempt(connection, attempt_id):
    """Retrieve one reviewer attempt."""

    return connection.execute(
        "SELECT * FROM benchmark_attempts WHERE id = ?",
        (attempt_id,),
    ).fetchone()


def _validate_lease_duration(lease_duration_seconds):
    if lease_duration_seconds is None or isinstance(lease_duration_seconds, bool) or not isinstance(lease_duration_seconds, int) or isinstance(lease_duration_seconds, float):
        raise ValueError("Lease duration must be an integer.")
    if lease_duration_seconds <= 0:
        raise ValueError("Lease duration must be a positive integer.")
    return lease_duration_seconds


def claim_attempt(connection, attempt_id, worker_id, lease_duration_seconds=300):
    """Atomically claim a queued or interrupted attempt for a worker and return (attempt_id, lease_generation) or None."""
    _validate_lease_duration(lease_duration_seconds)
    connection.execute("BEGIN IMMEDIATE")
    try:
        attempt = connection.execute(
            "SELECT status FROM benchmark_attempts WHERE id = ?",
            (attempt_id,),
        ).fetchone()
        if attempt is None or attempt["status"] not in ("queued", "interrupted"):
            connection.commit()
            return None

        cursor = connection.execute(
            """
            UPDATE benchmark_attempts
            SET status = 'running',
                worker_id = ?,
                lease_generation = lease_generation + 1,
                lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+' || ? || ' seconds'),
                started_at = COALESCE(started_at, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                finished_at = NULL,
                raw_review = NULL,
                error_message = NULL,
                external_review_url = NULL
            WHERE id = ?
              AND status IN ('queued', 'interrupted')
            """,
            (worker_id, lease_duration_seconds, attempt_id),
        )
        if cursor.rowcount == 1:
            updated = connection.execute(
                "SELECT lease_generation FROM benchmark_attempts WHERE id = ?",
                (attempt_id,),
            ).fetchone()
            connection.commit()
            return (attempt_id, updated["lease_generation"])
        connection.commit()
        return None
    except Exception:
        connection.rollback()
        raise


def renew_lease(connection, attempt_id, worker_id, lease_generation, lease_duration_seconds=300):
    """Renew the lease for an attempt if ownership matches and lease is not expired."""
    _validate_lease_duration(lease_duration_seconds)
    connection.execute("BEGIN IMMEDIATE")
    try:
        cursor = connection.execute(
            """
            UPDATE benchmark_attempts
            SET lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+' || ? || ' seconds')
            WHERE id = ?
              AND worker_id = ?
              AND lease_generation = ?
              AND status = 'running'
              AND lease_expires_at IS NOT NULL
              AND lease_expires_at >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            """,
            (lease_duration_seconds, attempt_id, worker_id, lease_generation),
        )
        success = (cursor.rowcount == 1)
        connection.commit()
        return success
    except Exception:
        connection.rollback()
        raise


def update_attempt_status(
    connection,
    attempt_id,
    new_status,
    raw_review=None,
    error_message=None,
    external_review_url=None,
    worker_id=None,
    lease_generation=None,
    override=False,
    reason=None,
):
    """Change an attempt's status with mandatory worker ownership or explicit administrative override."""

    if new_status not in {
        "queued", "running", "completed", "failed",
        "interrupted", "quota_limited", "unattempted"
    }:
        raise ValueError("Invalid attempt status.")

    connection.execute("BEGIN IMMEDIATE")
    try:
        attempt = connection.execute(
            "SELECT status, worker_id, lease_generation, lease_expires_at FROM benchmark_attempts WHERE id = ?",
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

        # Enforce worker ownership or explicit administrative override if worker is assigned or lease was generated
        requires_auth = (
            attempt["worker_id"] is not None
            or attempt["lease_generation"] > 0
        )

        if requires_auth and new_status in {"completed", "failed", "quota_limited", "interrupted", "running"}:
            if override:
                if not reason or not isinstance(reason, str) or not reason.strip():
                    raise ValueError("Administrative override requires a nonempty reason.")
                audit_prefix = f"[ADMIN OVERRIDE: {reason.strip()}] "
                error_message = audit_prefix + (error_message or "")
            else: # Not override
                if worker_id is None or lease_generation is None:
                    raise ValueError(
                        "Unauthorized status update: valid worker_id and lease_generation "
                        "are required for worker-owned transitions unless an explicit administrative override is provided."
                    )

                # If the attempt is currently unowned (worker_id is None), e.g. after recovery/interruption,
                # a direct worker status update without re-claiming is unauthorized.
                if attempt["worker_id"] is None:
                    connection.rollback()
                    return False

                # For transitions of already owned attempts, worker_id and lease_generation must match.
                if attempt["worker_id"] != worker_id:
                    connection.rollback()
                    return False
                if attempt["lease_generation"] != lease_generation:
                    connection.rollback()
                    return False
                if attempt["lease_expires_at"] is None:
                    connection.rollback()
                    return False
                current_time = connection.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')").fetchone()[0]
                if attempt["lease_expires_at"] < current_time:
                        connection.rollback()
                        return False

        if new_status == "running":
            connection.execute(
                """
                UPDATE benchmark_attempts
                SET status = ?,
                    worker_id = COALESCE(?, worker_id),
                    lease_expires_at = COALESCE(?, lease_expires_at),
                    started_at = COALESCE(started_at,
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    finished_at = NULL,
                    raw_review = NULL,
                    external_review_url = NULL,
                    error_message = COALESCE(?, error_message)
                WHERE id = ?
                """,
                (
                    new_status,
                    worker_id if (worker_id is not None and not override) else None,
                    connection.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+300 seconds')").fetchone()[0] if (worker_id is not None and not override) else None,
                    error_message, # Pass the error_message here
                    attempt_id,
                ),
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
                    error_message = CASE WHEN ? = 'completed' THEN NULL ELSE COALESCE(?, error_message) END,
                    external_review_url = COALESCE(?, external_review_url),
                    worker_id = NULL,
                    lease_expires_at = NULL
                WHERE id = ?
                """,
                (
                    new_status, raw_review, new_status, error_message,
                    external_review_url, attempt_id,
                ),
            )

        else:
            connection.execute(
                "UPDATE benchmark_attempts SET status = ? WHERE id = ?",
                (new_status, attempt_id),
            )

        connection.commit()
        return True
    except Exception:
        connection.rollback()
        raise


def recover_expired_attempts(connection, run_id):
    """Mark running attempts with expired or null leases as interrupted and invalidate worker ownership."""

    connection.execute("BEGIN IMMEDIATE")
    try:
        cursor = connection.execute(
            """
            UPDATE benchmark_attempts
            SET status = 'interrupted',
                finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                worker_id = NULL,
                lease_expires_at = NULL,
                lease_generation = lease_generation + 1
            WHERE run_id = ?
              AND status = 'running'
              AND (
                  lease_expires_at IS NULL
                  OR lease_expires_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
              )
            """,
            (run_id,),
        )
        count = cursor.rowcount
        connection.commit()
        return count
    except Exception:
        connection.rollback()
        raise


def mark_interrupted_attempts(connection, run_id):
    """Mark attempts left running after an interruption (legacy / explicit recovery)."""
    return recover_expired_attempts(connection, run_id)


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
    Return reviewer coverage grouped by provider, case, and context_condition.

    Each row reports actual attempt counts by outcome.
    """

    return connection.execute(
        """
        SELECT
            provider,
            case_id,
            context_condition,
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
        GROUP BY provider, case_id, context_condition
        ORDER BY provider, case_id, context_condition
        """,
        (run_id,),
    ).fetchall()

def get_coverage_matrix(connection, run_id):
    """
    Show all eight benchmark cases for every provider and context_condition in a run.

    Cases without attempts are explicitly marked as not started.
    """

    combinations = connection.execute(
        """
        SELECT DISTINCT provider, context_condition
        FROM benchmark_attempts
        WHERE run_id = ?
        ORDER BY provider, context_condition
        """,
        (run_id,),
    ).fetchall()

    cases = [f"{number:02d}" for number in range(1, 9)]

    matrix = []

    for combo in combinations:
        provider = combo["provider"]
        context_condition = combo["context_condition"]

        for case_id in cases:
            rows = connection.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM benchmark_attempts
                WHERE run_id = ?
                  AND provider = ?
                  AND case_id = ?
                  AND context_condition = ?
                GROUP BY status
                """,
                (run_id, provider, case_id, context_condition),
            ).fetchall()

            counts = {row["status"]: row["count"] for row in rows}
            total = sum(counts.values())
            attempted = total - counts.get("unattempted", 0)

            matrix.append({
                "provider": provider,
                "case_id": case_id,
                "context_condition": context_condition,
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

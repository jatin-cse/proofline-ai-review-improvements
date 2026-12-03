"""Execute reviewers and record their results in the benchmark ledger."""

import json
import uuid
import threading
import time
import sqlite3
import dataclasses

from benchmark.ledger import create_attempt, update_attempt_status, claim_attempt, renew_lease
from benchmark.reviewer import QuotaExceededError, json_default


class LeaseHeartbeatManager:
    """Manages periodic lease renewals in a background thread."""

    def __init__(
        self,
        db_path,
        attempt_id,
        worker_id,
        lease_generation,
        lease_duration_seconds=300,
        interval_seconds=10,
    ):
        self.db_path = db_path
        self.attempt_id = attempt_id
        self.worker_id = worker_id
        self.lease_generation = lease_generation
        self.lease_duration_seconds = lease_duration_seconds
        self.interval_seconds = interval_seconds
        self.ownership_lost = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=5.0)

    def _run(self):
        while not self._stop_event.is_set():
            elapsed = 0
            while elapsed < self.interval_seconds and not self._stop_event.is_set():
                time.sleep(0.5)
                elapsed += 0.5

            if self._stop_event.is_set():
                break

            success = False
            retries = 3
            for attempt in range(retries):
                if self._stop_event.is_set():
                    break
                try:
                    conn_uri = self.db_path
                    is_uri = conn_uri.startswith("file:") or conn_uri == ":memory:"
                    # For in-memory database to be shared, it must use the file: uri syntax with cache=shared.
                    # Note: We need a unique database name for shared memory, otherwise all tests share the same "memdb"
                    db_name = f"memdb_{self.attempt_id}"
                    if conn_uri == ":memory:":
                        conn_uri = f"file:{db_name}?mode=memory&cache=shared"
                        is_uri = True

                    with sqlite3.connect(conn_uri, uri=is_uri, timeout=5.0) as hb_conn:
                        hb_conn.execute("PRAGMA busy_timeout = 5000")
                        success = renew_lease(
                            hb_conn,
                            self.attempt_id,
                            self.worker_id,
                            self.lease_generation,
                            self.lease_duration_seconds,
                        )
                    if success:
                        break
                except sqlite3.OperationalError as e:
                    if "database is locked" in str(e) and attempt < retries - 1:
                        time.sleep(0.5)
                        continue
                    else:
                        break
                except Exception:
                    break

            # Check if renewal succeeded
            if not success:
                self.ownership_lost.set()
                break


def run_review(
    connection,
    reviewer,
    run_id,
    request,
    idempotency_key,
    base_commit=None,
    head_commit=None,
    trigger_type="manual",
    db_path=None,
    lease_duration_seconds=300,
    heartbeat_interval_seconds=10,
):
    """Run one reviewer and save its result or failure with lease management."""

    # Use the commits from the review request when no overrides are supplied.
    if base_commit is None:
        base_commit = request.base_commit

    if head_commit is None:
        head_commit = request.head_commit

    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider=reviewer.name,
        case_id=request.case_id,
        idempotency_key=idempotency_key,
        context_condition=request.context_condition,
        base_commit=base_commit,
        head_commit=head_commit,
        trigger_type=trigger_type,
        model=reviewer.config.model if hasattr(reviewer, 'config') else None,
    )

    request = dataclasses.replace(request, attempt_id=attempt_id)

    attempt = connection.execute(
        "SELECT status FROM benchmark_attempts WHERE id = ?",
        (attempt_id,),
    ).fetchone()

    # Do not execute an attempt that was already recorded or is not queued or interrupted.
    if attempt["status"] not in ("queued", "interrupted"):
        return attempt_id

    worker_id = f"worker-{uuid.uuid4()}"
    claim_res = claim_attempt(
        connection,
        attempt_id,
        worker_id,
        lease_duration_seconds=lease_duration_seconds,
    )

    if claim_res is None:
        return attempt_id

    _, lease_generation = claim_res

    # Determine database path for heartbeat thread
    resolved_db_path = db_path
    if not resolved_db_path:
        try:
            db_list = connection.execute("PRAGMA database_list").fetchall()
            for db in db_list:
                if db["name"] == "main" and db["file"]:
                    resolved_db_path = db["file"]
                    break
        except Exception:
            pass

    heartbeat_mgr = LeaseHeartbeatManager(
        db_path=resolved_db_path,
        attempt_id=attempt_id,
        worker_id=worker_id,
        lease_generation=lease_generation,
        lease_duration_seconds=lease_duration_seconds,
        interval_seconds=heartbeat_interval_seconds,
    )
    heartbeat_mgr.start()

    primary_exc = None
    try:
        result = reviewer.review(request)

        if heartbeat_mgr.ownership_lost.is_set():
            raise RuntimeError("Lease ownership lost during review execution.")

        metadata_json = json.dumps(
            result.metadata,
            sort_keys=True,
            default=json_default,
        )

        connection.execute("BEGIN IMMEDIATE")
        try:
            current_time = connection.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')").fetchone()[0]
            row = connection.execute(
                "SELECT status, worker_id, lease_generation, lease_expires_at FROM benchmark_attempts WHERE id = ?",
                (attempt_id,),
            ).fetchone()
            if (
                row is None
                or row["status"] != "running"
                or row["worker_id"] != worker_id
                or row["lease_generation"] != lease_generation
                or row["lease_expires_at"] is None
                or row["lease_expires_at"] < current_time
            ):
                connection.rollback()
                raise RuntimeError("Ownership lost or lease expired prior to result persistence.")

            cursor = connection.execute(
                """
                UPDATE benchmark_attempts
                SET status = 'completed',
                    model = COALESCE(?, model),
                    plan = COALESCE(?, plan),
                    result_metadata_json = ?,
                    raw_review = COALESCE(raw_review, ?),
                    external_review_url = COALESCE(external_review_url, ?),
                    finished_at = COALESCE(finished_at, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    worker_id = NULL,
                    lease_expires_at = NULL
                WHERE id = ?
                  AND worker_id = ?
                  AND lease_generation = ?
                  AND status = 'running'
                  AND lease_expires_at >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                """,
                (
                    result.model,
                    result.plan,
                    metadata_json,
                    result.raw_review,
                    result.external_review_url,
                    attempt_id,
                    worker_id,
                    lease_generation,
                ),
            )
            if cursor.rowcount == 0:
                connection.rollback()
                raise RuntimeError("Failed to update status and persist results: ownership lost or lease expired.")
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    except Exception as error:
        primary_exc = error
        status = "failed"
        if isinstance(error, QuotaExceededError) or "429" in str(error) or "quota" in str(error).lower() or "rate limit" in str(error).lower():
            status = "quota_limited"

        try:
            update_attempt_status(
                connection,
                attempt_id,
                status,
                error_message=str(error),
                worker_id=worker_id,
                lease_generation=lease_generation,
            )
        except Exception as update_err:
            if primary_exc and hasattr(primary_exc, "add_note"):
                primary_exc.add_note(f"Status update failed: {update_err}")

    finally:
        try:
            heartbeat_mgr.stop()
        except Exception as stop_err:
            if primary_exc and hasattr(primary_exc, "add_note"):
                primary_exc.add_note(f"Heartbeat stop failed: {stop_err}")

    return attempt_id

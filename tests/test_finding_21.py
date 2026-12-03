"""Tests for Finding #21: In-Memory Database Fallback and Lease Heartbeat."""

import time
import sqlite3
import pytest
from tests.test_runner import db
from benchmark.database import connect_database, initialize_database
from benchmark.ledger import create_run, create_attempt, claim_attempt, renew_lease, get_attempt
from benchmark.runner import LeaseHeartbeatManager, run_review
from benchmark.mock_reviewer import MockReviewer
from benchmark.reviewer import ReviewRequest


def test_in_memory_database_lease_and_heartbeat(tmp_path):
    """Test that in-memory database (:memory: or shared cache) correctly supports lease acquisition and heartbeat renewal without opening a separate empty DB."""
    connection = sqlite3.connect("file:memdb_test_21?mode=memory&cache=shared", uri=True)
    connection.row_factory = sqlite3.Row
    initialize_database(connection)

    run_id = create_run(connection, "In-Memory Run")
    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="mock",
        case_id="01",
        idempotency_key="mem-hb-01",
    )

    claim_res = claim_attempt(connection, attempt_id, "worker-mem-1", lease_duration_seconds=60)
    assert claim_res is not None
    _, lease_generation = claim_res

    mgr = LeaseHeartbeatManager(
        db_path="file:memdb_test_21?mode=memory&cache=shared",
        attempt_id=attempt_id,
        worker_id="worker-mem-1",
        lease_generation=lease_generation,
        lease_duration_seconds=60,
        interval_seconds=0.2,
    )
    mgr.start()
    time.sleep(0.6)
    mgr.stop()

    assert not mgr.ownership_lost.is_set()

    attempt = get_attempt(connection, attempt_id)
    assert attempt["status"] == "running"
    connection.close()


def test_run_review_with_in_memory_database():
    """Test full run_review using an in-memory database."""
    connection = sqlite3.connect("file:memdb_review_21?mode=memory&cache=shared", uri=True)
    connection.row_factory = sqlite3.Row
    initialize_database(connection)

    run_id = create_run(connection, "In-Memory Review Run")
    request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc1234",
        head_commit="def5678",
    )

    attempt_id = run_review(
        connection=connection,
        reviewer=MockReviewer(),
        run_id=run_id,
        request=request,
        idempotency_key="mem-review-01",
        db_path="file:memdb_review_21?mode=memory&cache=shared",
    )

    attempt = get_attempt(connection, attempt_id)
    assert attempt["status"] == "completed"
    connection.close()


def test_heartbeat_renewal_incorrect_generation_fails(db):
    """Test that an incorrect lease generation cannot renew another attempt's lease."""
    connection, db_path = db
    run_id = create_run(connection, "Wrong Gen Test")
    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="mock",
        case_id="01",
        idempotency_key="wrong-gen-01",
    )
    claim_res = claim_attempt(connection, attempt_id, "worker-1", lease_duration_seconds=60)
    _, gen = claim_res

    # Try renewing with gen + 1
    with sqlite3.connect(db_path) as hb_conn:
        success = renew_lease(hb_conn, attempt_id, "worker-1", gen + 1, 60)
    assert not success


def test_failed_heartbeat_does_not_report_success(db):
    """Test that a failed heartbeat renewal correctly sets ownership_lost."""
    connection, db_path = db
    run_id = create_run(connection, "Failed HB Test")
    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="mock",
        case_id="01",
        idempotency_key="failed-hb-01",
    )
    claim_res = claim_attempt(connection, attempt_id, "worker-1", lease_duration_seconds=60)
    _, gen = claim_res

    mgr = LeaseHeartbeatManager(
        db_path=db_path,
        attempt_id=attempt_id,
        worker_id="worker-1",
        lease_generation=gen,
        lease_duration_seconds=60,
        interval_seconds=0.2,
    )
    mgr.start()

    # Invalidate lease generation in database while manager is running
    connection.execute("UPDATE benchmark_attempts SET lease_generation = lease_generation + 1 WHERE id = ?", (attempt_id,))
    connection.commit()

    time.sleep(0.6)
    mgr.stop()

    assert mgr.ownership_lost.is_set()

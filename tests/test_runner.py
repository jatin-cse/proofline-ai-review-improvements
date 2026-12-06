import json
import time
import sqlite3
import pytest

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import create_run, get_attempt
from benchmark.mock_reviewer import MockReviewer
from benchmark.reviewer import ReviewRequest
from benchmark.runner import run_review, LeaseHeartbeatManager


@pytest.fixture
def db(tmp_path):
    db_path = tmp_path / "runner_test.sqlite3"
    connection = connect_database(db_path)
    initialize_database(connection)
    yield connection, str(db_path)
    connection.close()


def create_request():
    return ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc123",
        head_commit="def456",
    )


def test_runner_saves_successful_review(db):
    connection, db_path = db
    run_id = create_run(connection, "Runner integration test")

    attempt_id = run_review(
        connection=connection,
        reviewer=MockReviewer(),
        run_id=run_id,
        request=create_request(),
        idempotency_key="mock-review-001",
        base_commit="abc123",
        head_commit="def456",
        db_path=db_path,
    )

    attempt = get_attempt(connection, attempt_id)

    assert attempt["status"] == "completed"
    assert "Mock review for case 01" in attempt["raw_review"]
    assert attempt["model"] == "mock-model"
    assert attempt["plan"] == "local-test"

    metadata = json.loads(attempt["result_metadata_json"])
    assert metadata["simulated"] is True
    assert attempt["base_commit"] == "abc123"
    assert attempt["head_commit"] == "def456"


def test_runner_does_not_repeat_completed_attempt(db):
    connection, db_path = db
    run_id = create_run(connection, "Duplicate execution test")

    first_id = run_review(
        connection,
        MockReviewer(),
        run_id,
        create_request(),
        "mock-review-002",
        db_path=db_path,
    )

    second_id = run_review(
        connection,
        MockReviewer(),
        run_id,
        create_request(),
        "mock-review-002",
        db_path=db_path,
    )

    assert first_id == second_id

    attempts = connection.execute(
        "SELECT COUNT(*) FROM benchmark_attempts"
    ).fetchone()[0]

    assert attempts == 1


def test_runner_records_reviewer_failure(db):
    connection, db_path = db
    class FailingReviewer:
        name = "failing-mock"

        def review(self, request):
            raise RuntimeError("Simulated provider failure")

    run_id = create_run(connection, "Failure handling test")

    attempt_id = run_review(
        connection,
        FailingReviewer(),
        run_id,
        create_request(),
        "failing-review-001",
        db_path=db_path,
    )

    attempt = get_attempt(connection, attempt_id)

    assert attempt["status"] == "failed"
    assert attempt["error_message"] == "Simulated provider failure"


def test_runner_records_quota_limited(db):
    connection, db_path = db
    class QuotaReviewer:
        name = "quota-mock"

        def review(self, request):
            from benchmark.reviewer import QuotaExceededError
            raise QuotaExceededError("Rate limit exceeded")

    run_id = create_run(connection, "Quota handling test")

    attempt_id = run_review(
        connection,
        QuotaReviewer(),
        run_id,
        create_request(),
        "quota-review-001",
        db_path=db_path,
    )

    attempt = get_attempt(connection, attempt_id)

    assert attempt["status"] == "quota_limited"
    assert "Rate limit exceeded" in attempt["error_message"]


# --- New Lease, Heartbeat & Concurrency Runner Tests ---

def test_heartbeat_manager_renewal_and_termination(db):
    """Test items 6 & 17: Successful heartbeat renewal and thread termination/joining."""
    connection, db_path = db
    run_id = create_run(connection, "Heartbeat test run")

    from benchmark.ledger import claim_attempt
    attempt_id = create_request() # or create attempt directly
    from benchmark.ledger import create_attempt
    a_id = create_attempt(connection, run_id, "mock", "01", "hb-key-001")

    claim_res = claim_attempt(connection, a_id, "worker-hb-1", lease_duration_seconds=60)
    assert claim_res is not None
    _, gen = claim_res

    mgr = LeaseHeartbeatManager(
        db_path=db_path,
        attempt_id=a_id,
        worker_id="worker-hb-1",
        lease_generation=gen,
        lease_duration_seconds=60,
        interval_seconds=1,
    )
    mgr.start()
    time.sleep(1.5)
    mgr.stop()

    assert not mgr._thread.is_alive()


def test_heartbeat_ownership_loss_behavior(db):
    """Test item 15: Heartbeat detects ownership loss when lease expires or is stolen."""
    connection, db_path = db
    run_id = create_run(connection, "Ownership loss test")
    from benchmark.ledger import create_attempt, claim_attempt
    a_id = create_attempt(connection, run_id, "mock", "01", "owner-loss-001")
    _, gen = claim_attempt(connection, a_id, "worker-1", lease_duration_seconds=300)

    mgr = LeaseHeartbeatManager(
        db_path=db_path,
        attempt_id=a_id,
        worker_id="worker-1",
        lease_generation=gen,
        lease_duration_seconds=300,
        interval_seconds=0.2,
    )
    mgr.start()

    # Simulate another worker stealing/updating generation
    connection.execute("UPDATE benchmark_attempts SET lease_generation = lease_generation + 1 WHERE id = ?", (a_id,))
    connection.commit()

    time.sleep(0.6)
    mgr.stop()

    assert mgr.ownership_lost.is_set()


def test_reviewer_exception_cleanup(db):
    """Test item 16: Reviewer exception correctly stops heartbeat and cleans up without hanging."""
    connection, db_path = db
    run_id = create_run(connection, "Exception cleanup test")

    class ExceptionReviewer:
        name = "exc-reviewer"
        def review(self, request):
            raise ValueError("Boom")

    attempt_id = run_review(
        connection=connection,
        reviewer=ExceptionReviewer(),
        run_id=run_id,
        request=create_request(),
        idempotency_key="exc-test-001",
        db_path=db_path,
    )

    attempt = get_attempt(connection, attempt_id)
    assert attempt["status"] == "failed"
    assert "Boom" in attempt["error_message"]


def test_runner_serializes_datetime_and_special_metadata(db):
    """Test that runner successfully serializes metadata containing datetime, UUID, and Path objects."""
    import datetime
    import uuid
    from pathlib import Path
    from benchmark.reviewer import ReviewResult

    connection, db_path = db
    run_id = create_run(connection, "Metadata serialization test")

    class MetadataReviewer:
        name = "metadata-mock"

        def review(self, request):
            return ReviewResult(
                raw_review="Review with special metadata.",
                model="test-model",
                metadata={
                    "run_time": datetime.datetime(2026, 11, 22, 12, 0, 0),
                    "run_date": datetime.date(2026, 11, 22),
                    "session_id": uuid.uuid4(),
                    "report_path": Path("/tmp/report.json"),
                    "custom_flag": True,
                },
            )

    attempt_id = run_review(
        connection=connection,
        reviewer=MetadataReviewer(),
        run_id=run_id,
        request=create_request(),
        idempotency_key="metadata-review-001",
        db_path=db_path,
    )

    attempt = get_attempt(connection, attempt_id)
    assert attempt["status"] == "completed"

    metadata = json.loads(attempt["result_metadata_json"])
    assert metadata["custom_flag"] is True
    assert "2026-11-22" in metadata["run_time"]
    assert metadata["run_date"] == "2026-11-22"
    assert isinstance(metadata["session_id"], str)
    assert isinstance(metadata["report_path"], str)

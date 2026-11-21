
import json

import pytest

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import create_run, get_attempt
from benchmark.mock_reviewer import MockReviewer
from benchmark.reviewer import ReviewRequest
from benchmark.runner import run_review


@pytest.fixture
def db():
    connection = connect_database(":memory:")
    initialize_database(connection)
    yield connection
    connection.close()


def create_request():
    return ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc123",
        head_commit="def456",
    )


def test_runner_saves_successful_review(db):
    run_id = create_run(db, "Runner integration test")

    attempt_id = run_review(
        connection=db,
        reviewer=MockReviewer(),
        run_id=run_id,
        request=create_request(),
        idempotency_key="mock-review-001",
        base_commit="abc123",
        head_commit="def456",
    )

    attempt = get_attempt(db, attempt_id)

    assert attempt["status"] == "completed"
    assert "Mock review for case 01" in attempt["raw_review"]
    assert attempt["model"] == "mock-model"
    assert attempt["plan"] == "local-test"

    metadata = json.loads(attempt["result_metadata_json"])
    assert metadata["simulated"] is True
    assert attempt["base_commit"] == "abc123"
    assert attempt["head_commit"] == "def456"

def test_runner_does_not_repeat_completed_attempt(db):
    run_id = create_run(db, "Duplicate execution test")

    first_id = run_review(
        db,
        MockReviewer(),
        run_id,
        create_request(),
        "mock-review-002",
    )

    second_id = run_review(
        db,
        MockReviewer(),
        run_id,
        create_request(),
        "mock-review-002",
    )

    assert first_id == second_id

    attempts = db.execute(
        "SELECT COUNT(*) FROM benchmark_attempts"
    ).fetchone()[0]

    assert attempts == 1


def test_runner_records_reviewer_failure(db):
    class FailingReviewer:
        name = "failing-mock"

        def review(self, request):
            raise RuntimeError("Simulated provider failure")

    run_id = create_run(db, "Failure handling test")

    attempt_id = run_review(
        db,
        FailingReviewer(),
        run_id,
        create_request(),
        "failing-review-001",
    )

    attempt = get_attempt(db, attempt_id)

    assert attempt["status"] == "failed"
    assert attempt["error_message"] == "Simulated provider failure"


def test_runner_records_quota_limited(db):
    class QuotaReviewer:
        name = "quota-mock"

        def review(self, request):
            from benchmark.reviewer import QuotaExceededError
            raise QuotaExceededError("Rate limit exceeded")

    run_id = create_run(db, "Quota handling test")

    attempt_id = run_review(
        db,
        QuotaReviewer(),
        run_id,
        create_request(),
        "quota-review-001",
    )

    attempt = get_attempt(db, attempt_id)

    assert attempt["status"] == "quota_limited"
    assert "Rate limit exceeded" in attempt["error_message"]

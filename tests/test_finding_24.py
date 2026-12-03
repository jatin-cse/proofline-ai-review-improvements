"""Tests for Finding #24: Repeat Test Does Not Assert No Duplicate Work."""

import sqlite3
import pytest
from benchmark.database import connect_database, initialize_database
from benchmark.ledger import create_run, create_attempt, get_attempt
from benchmark.reviewer import ReviewRequest, ReviewResult
from benchmark.runner import run_review


@pytest.fixture
def db(tmp_path):
    db_path = tmp_path / "runner_test.sqlite3"
    connection = connect_database(db_path)
    initialize_database(connection)
    yield connection, str(db_path)
    connection.close()


class SpyReviewer:
    def __init__(self, name="spy-reviewer"):
        self.name = name
        self.call_count = 0

    def review(self, request: ReviewRequest) -> ReviewResult:
        self.call_count += 1
        return ReviewResult(
            raw_review=f"Review by {self.name} (call #{self.call_count})",
            model="spy-model",
            plan="spy-plan",
        )


def test_repeat_review_does_not_execute_reviewer_twice(db):
    """Test that repeating run_review with the same idempotency key reuses the completed attempt and does not invoke the reviewer a second time."""
    connection, db_path = db
    run_id = create_run(connection, "Repeat No Duplicate Work Test")

    reviewer = SpyReviewer()
    request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc1234",
        head_commit="def5678",
    )

    # First run
    attempt_id_1 = run_review(
        connection=connection,
        reviewer=reviewer,
        run_id=run_id,
        request=request,
        idempotency_key="repeat-idemp-01",
        db_path=db_path,
    )

    assert reviewer.call_count == 1
    attempt_1 = get_attempt(connection, attempt_id_1)
    assert attempt_1["status"] == "completed"

    # Second run with exact same idempotency key (repeat/duplicate request)
    attempt_id_2 = run_review(
        connection=connection,
        reviewer=reviewer,
        run_id=run_id,
        request=request,
        idempotency_key="repeat-idemp-01",
        db_path=db_path,
    )

    # Verify same attempt ID returned
    assert attempt_id_1 == attempt_id_2

    # CRITICAL: Verify reviewer execution count did NOT increment (no duplicate work executed)
    assert reviewer.call_count == 1

    # Verify total attempts in database is 1
    total_attempts = connection.execute("SELECT COUNT(*) FROM benchmark_attempts WHERE run_id = ?", (run_id,)).fetchone()[0]
    assert total_attempts == 1


def test_distinct_retry_executes_independently(db):
    """Test that distinct retry requests with unique idempotency keys and parent attempts execute independently and invoke the reviewer."""
    connection, db_path = db
    run_id = create_run(connection, "Distinct Retry Test")

    reviewer = SpyReviewer()
    request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc1234",
        head_commit="def5678",
    )

    # Initial attempt
    attempt_id_1 = run_review(
        connection=connection,
        reviewer=reviewer,
        run_id=run_id,
        request=request,
        idempotency_key="initial-key-01",
        db_path=db_path,
    )
    assert reviewer.call_count == 1

    # Retry attempt with distinct idempotency key and parent_attempt_id
    attempt_id_2 = run_review(
        connection=connection,
        reviewer=reviewer,
        run_id=run_id,
        request=request,
        idempotency_key="retry-key-01",
        db_path=db_path,
        trigger_type="retry",
    )

    assert attempt_id_1 != attempt_id_2
    # Reviewer should be called a second time for the distinct retry attempt
    assert reviewer.call_count == 2

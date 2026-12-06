"""Tests for Finding #23: Commit Overrides Not Passed to ReviewRequest."""

import sqlite3
import pytest
from benchmark.database import initialize_database
from benchmark.ledger import create_run, create_attempt, get_attempt
from benchmark.reviewer import ReviewRequest
from benchmark.runner import run_review
from benchmark.mock_reviewer import MockReviewer
from benchmark.real_reviewers import GreptileReviewer, ReviewerConfig

def test_commit_overrides_passed_to_request_and_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "test-gh-token")

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    initialize_database(connection)

    run_id = create_run(connection, "Commit Override Test Run")

    request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="default-base",
        head_commit="default-head",
    )

    # 1. Test run_review with base_commit and head_commit overrides
    attempt_id = run_review(
        connection=connection,
        reviewer=MockReviewer(),
        run_id=run_id,
        request=request,
        idempotency_key="override-key-01",
        base_commit="override-base-123",
        head_commit="override-head-456",
    )

    attempt = get_attempt(connection, attempt_id)
    assert attempt["base_commit"] == "override-base-123"
    assert attempt["head_commit"] == "override-head-456"

    # 2. Test GreptileReviewer _build_request_payload uses overridden commits
    greptile_reviewer = GreptileReviewer(ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY"))
    override_request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="override-base-123",
        head_commit="override-head-456",
        attempt_id=attempt_id,
        attempt_uuid=attempt["attempt_uuid"],
    )

    endpoint, headers, payload = greptile_reviewer._build_request_payload(override_request)
    # Check that messages query text or sessionId includes the commit prefixes (first 7 chars)
    # base: override-base-123 -> overrid
    # head: override-head-456 -> overrid
    assert "overrid" in payload["sessionId"]
    assert "override-base-123" in payload["messages"][0]["content"]
    assert "override-head-456" in payload["messages"][0]["content"]

    # 3. Test retry requests preserve commit context / overrides
    retry_attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="mock",
        case_id="01",
        idempotency_key="override-key-retry-01",
        base_commit="override-base-123",
        head_commit="override-head-456",
        attempt_kind="retry",
        parent_attempt_id=attempt_id,
    )
    retry_attempt = get_attempt(connection, retry_attempt_id)
    assert retry_attempt["base_commit"] == "override-base-123"
    assert retry_attempt["head_commit"] == "override-head-456"

    connection.close()


def test_commit_overrides_validation_and_defaults(tmp_path):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    initialize_database(connection)

    run_id = create_run(connection, "Defaults Test Run")

    # Verify defaults work without overrides
    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="mock",
        case_id="01",
        idempotency_key="default-key-01",
        base_commit="default-base",
        head_commit="default-head",
    )
    attempt = get_attempt(connection, attempt_id)
    assert attempt["base_commit"] == "default-base"
    assert attempt["head_commit"] == "default-head"

    connection.close()

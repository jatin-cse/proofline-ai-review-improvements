import json
import pytest
import sqlite3
from benchmark.database import connect_database, initialize_database
from benchmark.ledger import create_run, create_attempt, get_attempt
from benchmark.reviewer import ReviewRequest
from benchmark.real_reviewers import GreptileReviewer, ReviewerConfig

def test_greptile_payload_uses_attempt_uuid_not_attempt_id(tmp_path, monkeypatch):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "test-gh-token")

    db_path = tmp_path / "test.sqlite3"
    db = connect_database(db_path)
    initialize_database(db)

    run_id = create_run(db, "Test Run")
    attempt_id = create_attempt(
        db,
        run_id=run_id,
        provider="greptile",
        case_id="01",
        idempotency_key="key-01",
    )

    attempt = get_attempt(db, attempt_id)
    attempt_uuid = attempt["attempt_uuid"]
    assert attempt_uuid is not None

    reviewer = GreptileReviewer(ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY"))
    request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc1234",
        head_commit="def5678",
        attempt_id=attempt_id,
        attempt_uuid=attempt_uuid,
    )

    endpoint, headers, payload = reviewer._build_request_payload(request)
    session_id = payload["sessionId"]

    # Verify session_id contains the attempt_uuid, NOT the local attempt_id integer
    assert attempt_uuid in session_id
    assert f"att-{attempt_id}" not in session_id

    db.close()


def test_greptile_payload_missing_uuid_raises_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "test-gh-token")

    reviewer = GreptileReviewer(ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY"))
    request = ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc1234",
        head_commit="def5678",
        attempt_id=None,
        attempt_uuid=None,  # Missing UUID and attempt_id
    )

    with pytest.raises(ValueError, match="attempt_uuid is required"):
        reviewer._build_request_payload(request)


def test_distinct_uuid_for_retries_and_repeats(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    db = connect_database(db_path)
    initialize_database(db)

    run_id = create_run(db, "Test Run")
    p1_id = create_attempt(
        db, run_id=run_id, provider="greptile", case_id="01", idempotency_key="key-p1"
    )
    p1 = get_attempt(db, p1_id)

    p2_id = create_attempt(
        db, run_id=run_id, provider="greptile", case_id="01", idempotency_key="key-p2",
        attempt_kind="retry", parent_attempt_id=p1_id
    )
    p2 = get_attempt(db, p2_id)

    assert p1["attempt_uuid"] != p2["attempt_uuid"]
    assert p1["id"] != p2["id"]

    db.close()

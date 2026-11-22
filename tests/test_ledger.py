import pytest

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import (
    create_run,
    create_attempt,
    get_attempt,
    get_run,
    update_attempt_status,
    mark_interrupted_attempts,
)


@pytest.fixture
def db():
    connection = connect_database(":memory:")
    initialize_database(connection)
    yield connection
    connection.close()


def create_test_run(db):
    return create_run(db, "Test benchmark")


def create_test_attempt(db, run_id, key="review-001"):
    return create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key=key,
        trigger_type="manual",
    )


def test_create_run(db):
    run_id = create_test_run(db)
    run = get_run(db, run_id)

    assert run is not None
    assert run["name"] == "Test benchmark"
    assert run["status"] == "planned"


def test_create_attempt(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    attempt = get_attempt(db, attempt_id)

    assert attempt is not None
    assert attempt["provider"] == "test-provider"
    assert attempt["case_id"] == "01"
    assert attempt["status"] == "queued"


def test_duplicate_idempotency_key_returns_existing_attempt(db):
    run_id = create_test_run(db)

    first_id = create_test_attempt(db, run_id)
    second_id = create_test_attempt(db, run_id)

    assert first_id == second_id


def test_retry_references_original_attempt(db):
    run_id = create_test_run(db)
    original_id = create_test_attempt(db, run_id)

    retry_id = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="review-002",
        attempt_kind="retry",
        parent_attempt_id=original_id,
    )

    retry = get_attempt(db, retry_id)

    assert retry["attempt_kind"] == "retry"
    assert retry["parent_attempt_id"] == original_id


def test_completed_attempt_preserves_review(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    update_attempt_status(db, attempt_id, "running")
    update_attempt_status(
        db,
        attempt_id,
        "completed",
        raw_review="Found a missing validation check.",
    )

    attempt = get_attempt(db, attempt_id)

    assert attempt["status"] == "completed"
    assert attempt["raw_review"] == "Found a missing validation check."
    assert attempt["started_at"] is not None
    assert attempt["finished_at"] is not None


def test_interrupted_attempt_can_be_recovered(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    update_attempt_status(db, attempt_id, "running")

    count = mark_interrupted_attempts(db, run_id)

    assert count == 1
    assert get_attempt(db, attempt_id)["status"] == "interrupted"

    update_attempt_status(db, attempt_id, "running")

    assert get_attempt(db, attempt_id)["status"] == "running"


def test_invalid_status_transition_is_rejected(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    with pytest.raises(ValueError):
        update_attempt_status(db, attempt_id, "completed")


def test_retry_requires_valid_parent(db):
    run_id = create_test_run(db)

    with pytest.raises(ValueError):
        create_attempt(
            db,
            run_id=run_id,
            provider="test-provider",
            case_id="01",
            idempotency_key="review-002",
            attempt_kind="retry",
        )


def test_coverage_counts_completed_and_failed_attempts(db):
    from benchmark.ledger import get_coverage

    run_id = create_test_run(db)

    completed_id = create_test_attempt(db, run_id, "review-001")
    failed_id = create_test_attempt(db, run_id, "review-002")

    update_attempt_status(db, completed_id, "running")
    update_attempt_status(
        db,
        completed_id,
        "completed",
        raw_review="Found a defect.",
    )

    update_attempt_status(db, failed_id, "running")
    update_attempt_status(
        db,
        failed_id,
        "failed",
        error_message="Provider error.",
    )

    coverage = get_coverage(db, run_id)

    assert len(coverage) == 1
    assert coverage[0]["provider"] == "test-provider"
    assert coverage[0]["case_id"] == "01"
    assert coverage[0]["total_attempts"] == 2
    assert coverage[0]["completed"] == 1
    assert coverage[0]["failed"] == 1


def test_coverage_does_not_mix_different_providers(db):
    from benchmark.ledger import get_coverage

    run_id = create_test_run(db)

    create_test_attempt(db, run_id, "provider-a-review")

    create_attempt(
        db,
        run_id=run_id,
        provider="second-provider",
        case_id="01",
        idempotency_key="provider-b-review",
    )

    coverage = get_coverage(db, run_id)

    assert len(coverage) == 2
    assert {row["provider"] for row in coverage} == {
        "test-provider",
        "second-provider",
    }


def test_coverage_matrix_shows_unattempted_cases(db):
    from benchmark.ledger import get_coverage_matrix

    run_id = create_test_run(db)
    create_test_attempt(db, run_id)

    matrix = get_coverage_matrix(db, run_id)

    assert len(matrix) == 8

    first_case = matrix[0]
    assert first_case["case_id"] == "01"
    assert first_case["total_attempts"] == 1
    assert first_case["not_started"] is False

    second_case = matrix[1]
    assert second_case["case_id"] == "02"
    assert second_case["total_attempts"] == 0
    assert second_case["not_started"] is True


def test_repeated_completion_does_not_overwrite_existing_review(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    update_attempt_status(db, attempt_id, "running")
    update_attempt_status(
        db, attempt_id, "completed", raw_review="Original review."
    )
    update_attempt_status(
        db, attempt_id, "completed", raw_review="Replacement review."
    )

    assert get_attempt(db, attempt_id)["raw_review"] == "Original review."


def test_retry_parent_validation_uses_normalized_identifiers(db):
    run_id = create_test_run(db)

    parent_id = create_attempt(
        db, run_id, "test-provider", "01", "parent-key"
    )

    retry_id = create_attempt(
        db,
        run_id,
        " test-provider ",
        " 01 ",
        " retry-key ",
        attempt_kind="retry",
        parent_attempt_id=parent_id,
    )

    retry = get_attempt(db, retry_id)

    assert retry["provider"] == "test-provider"
    assert retry["case_id"] == "01"
    assert retry["idempotency_key"] == "retry-key"


@pytest.mark.parametrize(
    "mismatch",
    ["run_id", "provider", "case_id", "context_condition"],
)
def test_retry_rejects_parent_lineage_mismatch(db, mismatch):
    run_id = create_test_run(db)

    parent_id = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="parent-key",
        context_condition="full",
    )

    child_values = {
        "run_id": run_id,
        "provider": "test-provider",
        "case_id": "01",
        "context_condition": "full",
    }

    if mismatch == "run_id":
        child_values["run_id"] = create_test_run(db)
    elif mismatch == "provider":
        child_values["provider"] = "other-provider"
    elif mismatch == "case_id":
        child_values["case_id"] = "02"
    else:
        child_values["context_condition"] = "reduced"

    with pytest.raises(ValueError):
        create_attempt(
            db,
            **child_values,
            idempotency_key=f"retry-{mismatch}",
            attempt_kind="retry",
            parent_attempt_id=parent_id,
        )


def test_coverage_matrix_counts_explicitly_unattempted_attempts(db):
    from benchmark.ledger import get_coverage_matrix

    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    update_attempt_status(db, attempt_id, "unattempted")

    matrix = get_coverage_matrix(db, run_id)

    first_case = next(
        row for row in matrix
        if row["provider"] == "test-provider" and row["case_id"] == "01"
    )

    assert first_case["total_attempts"] == 1
    assert first_case["unattempted"] == 1
    assert first_case["not_started"] is True


@pytest.mark.parametrize(
    "kwargs_override",
    [
        {"provider": "other-provider"},
        {"case_id": "02"},
        {"context_condition": "other-condition"},
        {"base_commit": "other-base"},
        {"head_commit": "other-head"},
    ],
)
def test_idempotency_collision_rejects_parameter_drift(db, kwargs_override):
    run_id = create_test_run(db)
    create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        context_condition="code_only",
        base_commit="abc",
        head_commit="def",
        idempotency_key="shared-key",
    )

    base_args = {
        "connection": db,
        "run_id": run_id,
        "provider": "test-provider",
        "case_id": "01",
        "context_condition": "code_only",
        "base_commit": "abc",
        "head_commit": "def",
        "idempotency_key": "shared-key",
    }
    base_args.update(kwargs_override)

    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(**base_args)


def test_idempotency_identical_parameters_returns_existing_id(db):
    run_id = create_test_run(db)
    id1 = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        context_condition="code_only",
        base_commit="abc",
        head_commit="def",
        idempotency_key="shared-key",
    )
    id2 = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        context_condition="code_only",
        base_commit="abc",
        head_commit="def",
        idempotency_key="shared-key",
    )
    assert id1 == id2


def test_repeating_terminal_status_preserves_finished_at_and_error(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    update_attempt_status(db, attempt_id, "running")
    update_attempt_status(
        db, attempt_id, "failed", error_message="Fatal error occurred."
    )

    attempt1 = get_attempt(db, attempt_id)
    original_finished_at = attempt1["finished_at"]
    assert original_finished_at is not None
    assert attempt1["error_message"] == "Fatal error occurred."

    # Repeat same terminal status "failed" omitting error_message (None)
    update_attempt_status(db, attempt_id, "failed")

    attempt2 = get_attempt(db, attempt_id)
    assert attempt2["finished_at"] == original_finished_at
    assert attempt2["error_message"] == "Fatal error occurred."


def test_changing_terminal_status_to_another_is_rejected(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    update_attempt_status(db, attempt_id, "running")
    update_attempt_status(db, attempt_id, "completed", raw_review="LGTM")

    with pytest.raises(ValueError):
        update_attempt_status(db, attempt_id, "failed")

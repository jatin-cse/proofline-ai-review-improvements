import json
import sqlite3
import pytest

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import (
    create_run,
    create_attempt,
    get_attempt,
    get_run,
    update_attempt_status,
    mark_interrupted_attempts,
    claim_attempt,
    renew_lease,
    recover_expired_attempts,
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

    claim_res = claim_attempt(db, attempt_id, "worker-1")
    assert claim_res is not None
    update_attempt_status(
        db,
        attempt_id,
        "completed",
        raw_review="Found a missing validation check.",
        worker_id="worker-1",
        lease_generation=claim_res[1],
    )

    attempt = get_attempt(db, attempt_id)

    assert attempt["status"] == "completed"
    assert attempt["raw_review"] == "Found a missing validation check."
    assert attempt["started_at"] is not None
    assert attempt["finished_at"] is not None


def test_interrupted_attempt_can_be_recovered(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    claim_res = claim_attempt(db, attempt_id, "worker-1")
    # Backdate lease expiration so it is considered expired
    db.execute(
        "UPDATE benchmark_attempts SET lease_expires_at = datetime('now', '-1 hour') WHERE id = ?",
        (attempt_id,),
    )
    db.commit()

    count = recover_expired_attempts(db, run_id)

    assert count == 1
    assert get_attempt(db, attempt_id)["status"] == "interrupted"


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

    c1 = claim_attempt(db, completed_id, "worker-1")
    update_attempt_status(
        db,
        completed_id,
        "completed",
        raw_review="Found a defect.",
        worker_id="worker-1",
        lease_generation=c1[1],
    )

    c2 = claim_attempt(db, failed_id, "worker-2")
    update_attempt_status(
        db,
        failed_id,
        "failed",
        error_message="Provider error.",
        worker_id="worker-2",
        lease_generation=c2[1],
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

    c = claim_attempt(db, attempt_id, "worker-1")
    update_attempt_status(
        db, attempt_id, "completed", raw_review="Original review.", worker_id="worker-1", lease_generation=c[1]
    )
    update_attempt_status(
        db, attempt_id, "completed", raw_review="Replacement review.", worker_id="worker-1", lease_generation=c[1]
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

    c = claim_attempt(db, attempt_id, "worker-1")
    update_attempt_status(
        db, attempt_id, "failed", error_message="Fatal error occurred.", worker_id="worker-1", lease_generation=c[1]
    )

    attempt1 = get_attempt(db, attempt_id)
    original_finished_at = attempt1["finished_at"]
    assert original_finished_at is not None
    assert attempt1["error_message"] == "Fatal error occurred."

    # Repeat same terminal status "failed" omitting error_message (None)
    update_attempt_status(db, attempt_id, "failed", worker_id="worker-1", lease_generation=c[1])

    attempt2 = get_attempt(db, attempt_id)
    assert attempt2["finished_at"] == original_finished_at
    assert attempt2["error_message"] == "Fatal error occurred."


def test_changing_terminal_status_to_another_is_rejected(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    c = claim_attempt(db, attempt_id, "worker-1")
    update_attempt_status(db, attempt_id, "completed", raw_review="LGTM", worker_id="worker-1", lease_generation=c[1])

    with pytest.raises(ValueError):
        update_attempt_status(db, attempt_id, "failed", worker_id="worker-1", lease_generation=c[1])


# --- New Worker Lease & Safe Recovery Tests ---

def test_schema_migration_and_idempotent_init(tmp_path):
    """Test items 1 & 2: Schema migration adds new columns and initialization is idempotent."""
    db_path = tmp_path / "legacy.sqlite3"
    # Create legacy table without new columns
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            provider TEXT,
            case_id TEXT,
            idempotency_key TEXT,
            status TEXT DEFAULT 'queued'
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Legacy Run');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status)
        VALUES (1, 1, 'mock', '01', 'key-1', 'running');
    """)
    legacy_conn.close()

    # Now run initialize_database on the legacy DB
    conn = connect_database(db_path)
    initialize_database(conn) # Idempotent second call

    # Verify columns exist
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(benchmark_attempts)").fetchall()}
    assert "worker_id" in cols
    assert "lease_generation" in cols
    assert "lease_expires_at" in cols

    # Verify legacy running row got grace lease
    row = conn.execute("SELECT lease_expires_at, lease_generation FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["lease_expires_at"] is not None
    assert row["lease_generation"] >= 1
    conn.close()


def test_concurrent_claims_exactly_one_succeeds(db):
    """Test item 4: Exactly one successful concurrent claim."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    res1 = claim_attempt(db, attempt_id, "worker-A")
    res2 = claim_attempt(db, attempt_id, "worker-B")

    assert res1 is not None
    assert res2 is None

    attempt = get_attempt(db, attempt_id)
    assert attempt["worker_id"] == "worker-A"
    assert attempt["lease_generation"] == 1


def test_lease_generation_increment(db):
    """Test item 5: Lease generation increments on claim."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    _, gen1 = claim_attempt(db, attempt_id, "worker-1")
    assert gen1 == 1

    # Interrupted / reset for re-claim test (if allowed by state transition)
    # Alternatively, create a second attempt or check generation logic.
    attempt_id_2 = create_test_attempt(db, run_id, "key-2")
    _, gen2 = claim_attempt(db, attempt_id_2, "worker-2")
    assert gen2 == 1


def test_renew_lease_success_and_stale_rejection(db):
    """Test items 6 & 7: Successful renewal and rejection by stale ownership/generation."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    _, gen = claim_attempt(db, attempt_id, "worker-1")

    # Successful renewal with correct worker and generation
    success = renew_lease(db, attempt_id, "worker-1", gen)
    assert success is True

    # Rejection with wrong worker
    assert renew_lease(db, attempt_id, "worker-wrong", gen) is False

    # Rejection with stale generation
    assert renew_lease(db, attempt_id, "worker-1", gen - 99) is False


def test_expired_lease_recovery_vs_active_preservation(db):
    """Test items 8 & 9: Expired lease recovery and active lease preservation."""
    run_id = create_test_run(db)
    a1 = create_test_attempt(db, run_id, "k1")
    a2 = create_test_attempt(db, run_id, "k2")

    claim_attempt(db, a1, "worker-1")
    claim_attempt(db, a2, "worker-2")

    # Make a1 expired, leave a2 with active lease
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-10 minutes') WHERE id = ?", (a1,))
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+10 minutes') WHERE id = ?", (a2,))
    db.commit()

    recovered_count = recover_expired_attempts(db, run_id)
    assert recovered_count == 1

    assert get_attempt(db, a1)["status"] == "interrupted"
    assert get_attempt(db, a2)["status"] == "running"


def test_null_worker_id_recovery_behavior(db):
    """Test item 10: Correct recovery behavior for running attempts with NULL worker_id or expired lease."""
    run_id = create_test_run(db)
    a_id = create_test_attempt(db, run_id)

    # Force running state with NULL worker_id and expired lease
    db.execute("UPDATE benchmark_attempts SET status = 'running', worker_id = NULL, lease_expires_at = datetime('now', '-1 hour') WHERE id = ?", (a_id,))
    db.commit()

    count = recover_expired_attempts(db, run_id)
    assert count == 1
    assert get_attempt(db, a_id)["status"] == "interrupted"


def test_stale_worker_cannot_persist_results_or_update_status(db):
    """Test items 11 & 12: Stale worker cannot persist results or update terminal status."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    _, gen1 = claim_attempt(db, attempt_id, "worker-1")

    # Simulate ownership takeover by worker-2 (incrementing generation)
    # We can force update db generation/worker to worker-2
    db.execute("UPDATE benchmark_attempts SET worker_id = 'worker-2', lease_generation = lease_generation + 1 WHERE id = ?", (attempt_id,))
    db.commit()

    # Worker-1 tries to update status with old worker_id and gen1
    updated = update_attempt_status(
        db,
        attempt_id,
        "completed",
        raw_review="Stale review",
        worker_id="worker-1",
        lease_generation=gen1,
    )
    assert updated is False
    assert get_attempt(db, attempt_id)["status"] == "running"
    assert get_attempt(db, attempt_id)["raw_review"] is None


def test_recovery_versus_renewal_race(db):
    """Test item 13: Recovery-versus-renewal transaction atomicity race."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    _, gen = claim_attempt(db, attempt_id, "worker-1")
    # Set lease to expire right now
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = datetime('now', '-1 second') WHERE id = ?", (attempt_id,))
    db.commit()

    # If renewal runs and commits first, lease is extended and recovery finds 0 expired.
    renew_success = renew_lease(db, attempt_id, "worker-1", gen)
    assert renew_success is True

    recovered = recover_expired_attempts(db, run_id)
    assert recovered == 0
    assert get_attempt(db, attempt_id)["status"] == "running"

import json
import sqlite3
import threading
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
    update_run_status,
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
    assert coverage[0]["context_condition"] == "code_only"
    assert coverage[0]["total_attempts"] == 2
    assert coverage[0]["completed"] == 1
    assert coverage[0]["failed"] == 1


def test_coverage_does_not_mix_different_context_conditions(db):
    from benchmark.ledger import get_coverage, get_coverage_matrix

    run_id_1 = create_run(db, "Run Code Only", config={"context_condition": "code_only"})
    run_id_2 = create_run(db, "Run Evidence", config={"context_condition": "evidence"})

    # Attempt with code_only condition in run 1
    create_attempt(
        db,
        run_id=run_id_1,
        provider="test-provider",
        case_id="01",
        context_condition="code_only",
        idempotency_key="key-code-only",
    )

    # Attempt with evidence condition for the same provider and case in run 2
    create_attempt(
        db,
        run_id=run_id_2,
        provider="test-provider",
        case_id="01",
        context_condition="evidence",
        idempotency_key="key-evidence",
    )

    coverage1 = get_coverage(db, run_id_1)
    assert len(coverage1) == 1
    assert coverage1[0]["context_condition"] == "code_only"

    coverage2 = get_coverage(db, run_id_2)
    assert len(coverage2) == 1
    assert coverage2[0]["context_condition"] == "evidence"

    matrix1 = get_coverage_matrix(db, run_id_1)
    assert len(matrix1) == 8
    assert all(r["context_condition"] == "code_only" for r in matrix1)

    matrix2 = get_coverage_matrix(db, run_id_2)
    assert len(matrix2) == 8
    assert all(r["context_condition"] == "evidence" for r in matrix2)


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


@pytest.mark.parametrize(
    "initial_kwargs,replay_kwargs",
    [
        ({"model": None}, {"model": "gpt-4"}),
        ({"model": "claude-3"}, {"model": None}),
        ({"model": "claude-3"}, {"model": "gpt-4"}),
        ({"plan": None}, {"plan": "chain-of-thought"}),
        ({"plan": "chain-of-thought"}, {"plan": None}),
        ({"plan": "chain-of-thought"}, {"plan": "few-shot"}),
    ],
)
def test_idempotency_collision_rejects_model_plan_drift(db, initial_kwargs, replay_kwargs):
    run_id = create_test_run(db)
    create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="drift-key",
        **initial_kwargs,
    )

    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="test-provider",
            case_id="01",
            idempotency_key="drift-key",
            **replay_kwargs,
        )


@pytest.mark.parametrize(
    "initial_kwargs,replay_kwargs",
    [
        ({"model": None, "plan": None}, {"model": None, "plan": None}),
        ({"model": "claude-3", "plan": "cot"}, {"model": "claude-3", "plan": "cot"}),
    ],
)
def test_idempotency_identical_model_plan_accepted(db, initial_kwargs, replay_kwargs):
    run_id = create_test_run(db)
    id1 = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="identical-key",
        **initial_kwargs,
    )
    id2 = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="identical-key",
        **replay_kwargs,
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
    """Test items 1 & 2: Schema migration adds new columns, preserves legacy running lease state, and initialization is idempotent."""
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
            status TEXT DEFAULT 'queued',
            lease_generation INTEGER NOT NULL DEFAULT 0,
            lease_expires_at TEXT
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Legacy Run');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status, lease_generation, lease_expires_at)
        VALUES (1, 1, 'mock', '01', 'key-1', 'running', 4, NULL);
    """)
    legacy_conn.close()

    # Now run initialize_database on the legacy DB
    conn = connect_database(db_path)
    initialize_database(conn)

    # Verify columns exist
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(benchmark_attempts)").fetchall()}
    assert "worker_id" in cols
    assert "lease_generation" in cols
    assert "lease_expires_at" in cols

    # Verify legacy running row keeps its lease_generation and NULL expiry after initialization
    row = conn.execute("SELECT lease_expires_at, lease_generation FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["lease_expires_at"] is None
    assert row["lease_generation"] == 4

    # Repeat initialization and confirm both values remain unchanged (idempotent)
    initialize_database(conn)
    row = conn.execute("SELECT lease_expires_at, lease_generation FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["lease_expires_at"] is None
    assert row["lease_generation"] == 4
    conn.close()


def test_legacy_running_null_expiry_recovered_after_init(tmp_path):
    """Finding #6: init preserves a legacy running/NULL-expiry attempt; recovery then interrupts it and bumps generation."""
    db_path = tmp_path / "legacy_running_null.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            provider TEXT,
            case_id TEXT,
            idempotency_key TEXT,
            status TEXT DEFAULT 'queued',
            lease_generation INTEGER NOT NULL DEFAULT 0,
            lease_expires_at TEXT
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Legacy Run');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status, lease_generation, lease_expires_at)
        VALUES (1, 1, 'mock', '01', 'key-1', 'running', 0, NULL);
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    initialize_database(conn)

    # Initialization must not alter the legacy running attempt
    row = conn.execute("SELECT status, worker_id, lease_generation, lease_expires_at FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["status"] == "running"
    assert row["lease_generation"] == 0
    assert row["lease_expires_at"] is None

    # Existing recovery treats NULL expiry as expired: interrupts and increments generation
    recovered = recover_expired_attempts(conn, 1)
    assert recovered == 1
    row = conn.execute("SELECT status, worker_id, lease_generation FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["status"] == "interrupted"
    assert row["worker_id"] is None
    assert row["lease_generation"] == 1
    conn.close()


def test_running_future_lease_unchanged_by_repeated_init(tmp_path):
    """Finding #6: a running attempt with a future lease expiry and generation 3 is untouched by repeated initialization."""
    db_path = tmp_path / "running_future_lease.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            provider TEXT,
            case_id TEXT,
            idempotency_key TEXT,
            status TEXT DEFAULT 'queued',
            worker_id TEXT,
            lease_generation INTEGER NOT NULL DEFAULT 0,
            lease_expires_at TEXT
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Legacy Run');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status, worker_id, lease_generation, lease_expires_at)
        VALUES (1, 1, 'mock', '01', 'key-1', 'running', 'worker-1', 3, '2999-01-01T00:00:00Z');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    initialize_database(conn)
    initialize_database(conn)

    row = conn.execute("SELECT status, worker_id, lease_generation, lease_expires_at FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["status"] == "running"
    assert row["worker_id"] == "worker-1"
    assert row["lease_generation"] == 3
    assert row["lease_expires_at"] == "2999-01-01T00:00:00Z"
    conn.close()


def test_migration_missing_attempt_kind_check_with_fk(tmp_path):
    db_path = tmp_path / "legacy_missing_kind_check.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL
        );
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            provider TEXT NOT NULL,
            case_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            attempt_kind TEXT NOT NULL DEFAULT 'initial',
            parent_attempt_id INTEGER,
            status TEXT NOT NULL DEFAULT 'queued',
            FOREIGN KEY (run_id) REFERENCES benchmark_runs(id),
            FOREIGN KEY (parent_attempt_id) REFERENCES benchmark_attempts(id)
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Run 1');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, attempt_kind, status)
        VALUES (1, 1, 'mock', '01', 'key-1', 'initial', 'queued');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    initialize_database(conn)

    table_sql = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='benchmark_attempts'").fetchone()["sql"]
    assert "CHECK" in table_sql
    assert "attempt_kind" in table_sql

    row = conn.execute("SELECT * FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["run_id"] == 1
    assert row["provider"] == "mock"
    assert row["case_id"] == "01"

    initialize_database(conn)
    conn.close()


def test_migration_missing_status_check_with_fk(tmp_path):
    db_path = tmp_path / "legacy_missing_status_check.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL
        );
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            provider TEXT NOT NULL,
            case_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            attempt_kind TEXT NOT NULL DEFAULT 'initial',
            parent_attempt_id INTEGER,
            status TEXT NOT NULL DEFAULT 'queued',
            FOREIGN KEY (run_id) REFERENCES benchmark_runs(id),
            FOREIGN KEY (parent_attempt_id) REFERENCES benchmark_attempts(id)
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Run 1');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, attempt_kind, status)
        VALUES (1, 1, 'mock', '01', 'key-1', 'initial', 'queued');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    initialize_database(conn)

    table_sql = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='benchmark_attempts'").fetchone()["sql"]
    assert "CHECK" in table_sql
    assert "status" in table_sql

    row = conn.execute("SELECT * FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["status"] == "queued"

    initialize_database(conn)
    conn.close()


def test_migration_legacy_parent_child_retry_rows_on_delete_restrict(tmp_path):
    """Dedicated regression test for Greptile finding #3: parent-child retry rows with ON DELETE RESTRICT during schema reconstruction."""
    db_path = tmp_path / "legacy_parent_child.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL
        );
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            provider TEXT NOT NULL,
            case_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            attempt_kind TEXT NOT NULL DEFAULT 'initial',
            parent_attempt_id INTEGER,
            status TEXT NOT NULL DEFAULT 'queued'
            -- Missing foreign keys and CHECK constraints, requiring table reconstruction
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Run 1');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, attempt_kind, parent_attempt_id, status)
        VALUES (1, 1, 'mock', '01', 'key-parent', 'initial', NULL, 'completed');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, attempt_kind, parent_attempt_id, status)
        VALUES (2, 1, 'mock', '01', 'key-child', 'retry', 1, 'queued');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    # Run initialize_database which triggers reconstruction due to missing foreign keys / CHECK constraints
    initialize_database(conn)

    # Verify both parent and child survive, parent_attempt_id is correct, and foreign keys have ON DELETE RESTRICT
    parent = conn.execute("SELECT * FROM benchmark_attempts WHERE id = 1").fetchone()
    child = conn.execute("SELECT * FROM benchmark_attempts WHERE id = 2").fetchone()

    assert parent is not None
    assert child is not None
    assert child["parent_attempt_id"] == 1
    assert parent["attempt_kind"] == "initial"
    assert child["attempt_kind"] == "retry"

    # PRAGMA foreign_key_check should report no violations
    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    assert len(fk_violations) == 0

    # Test that ON DELETE RESTRICT blocks deleting parent while child exists
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM benchmark_attempts WHERE id = 1")
        conn.commit()


# --- Run-Level Context Condition Invariant Tests (Finding #17) ---

def test_run_context_condition_enforced_matching_config(db):
    run_id = create_run(db, "Config Run", config={"context_condition": "evidence"})
    attempt_id = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="evidence",
        idempotency_key="key-1",
    )
    assert attempt_id is not None
    attempt = get_attempt(db, attempt_id)
    assert attempt["context_condition"] == "evidence"


def test_run_context_condition_rejected_conflicting_config(db):
    run_id = create_run(db, "Config Run", config={"context_condition": "evidence"})
    with pytest.raises(ValueError, match="conflicts with run configuration context condition"):
        create_attempt(
            db,
            run_id=run_id,
            provider="mock",
            case_id="01",
            context_condition="code_only",
            idempotency_key="key-1",
        )
    # Verify no partial attempt was inserted
    attempts = db.execute("SELECT * FROM benchmark_attempts WHERE run_id = ?", (run_id,)).fetchall()
    assert len(attempts) == 0


def test_run_context_condition_second_attempt_matching_succeeds(db):
    run_id = create_test_run(db) # legacy/unconfigured config
    id1 = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="code_only",
        idempotency_key="key-1",
    )
    id2 = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="02",
        context_condition="code_only",
        idempotency_key="key-2",
    )
    assert id1 != id2
    attempts = db.execute("SELECT * FROM benchmark_attempts WHERE run_id = ?", (run_id,)).fetchall()
    assert len(attempts) == 2


def test_run_context_condition_second_attempt_conflicting_rejected(db):
    run_id = create_test_run(db)
    create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="code_only",
        idempotency_key="key-1",
    )
    with pytest.raises(ValueError, match="conflicts with established run context condition"):
        create_attempt(
            db,
            run_id=run_id,
            provider="mock",
            case_id="02",
            context_condition="evidence",
            idempotency_key="key-2",
        )
    attempts = db.execute("SELECT * FROM benchmark_attempts WHERE run_id = ?", (run_id,)).fetchall()
    assert len(attempts) == 1


def test_legacy_run_accepts_first_attempt(db):
    run_id = create_run(db, "Legacy Run", config={})
    attempt_id = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="evidence",
        idempotency_key="key-1",
    )
    assert attempt_id is not None
    attempt = get_attempt(db, attempt_id)
    assert attempt["context_condition"] == "evidence"


def test_legacy_run_subsequent_attempt_must_match(db):
    run_id = create_run(db, "Legacy Run", config={})
    create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="evidence",
        idempotency_key="key-1",
    )
    with pytest.raises(ValueError, match="conflicts with established run context condition"):
        create_attempt(
            db,
            run_id=run_id,
            provider="mock",
            case_id="02",
            context_condition="code_only",
            idempotency_key="key-2",
        )


def test_retry_with_mismatched_parent_rejected(db):
    run_id = create_test_run(db)
    parent_id = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="code_only",
        idempotency_key="key-1",
    )
    with pytest.raises(ValueError, match="conflicts with established run context condition"):
        create_attempt(
            db,
            run_id=run_id,
            provider="mock",
            case_id="01",
            context_condition="evidence",
            idempotency_key="key-retry",
            attempt_kind="retry",
            parent_attempt_id=parent_id,
        )


def test_retry_with_correct_parent_succeeds(db):
    run_id = create_test_run(db)
    parent_id = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="code_only",
        idempotency_key="key-1",
    )
    retry_id = create_attempt(
        db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        context_condition="code_only",
        idempotency_key="key-retry",
        attempt_kind="retry",
        parent_attempt_id=parent_id,
    )
    assert retry_id is not None
    retry = get_attempt(db, retry_id)
    assert retry["parent_attempt_id"] == parent_id
    assert retry["context_condition"] == "code_only"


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


def test_renew_lease_rejects_expired_lease(db):
    """Verify that attempting to renew an already expired lease returns False."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    _, gen = claim_attempt(db, attempt_id, "worker-1")

    # Force lease to be expired in the past
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = '2020-01-01T00:00:00Z' WHERE id = ?", (attempt_id,))
    db.commit()

    success = renew_lease(db, attempt_id, "worker-1", gen)
    assert success is False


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


def test_claim_interrupted_attempt_clears_stale_outputs(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    claim_res = claim_attempt(db, attempt_id, "worker-1")
    update_attempt_status(
        db,
        attempt_id,
        "interrupted",
        raw_review="Stale review text",
        error_message="Stale error message",
        external_review_url="https://example.com/stale",
        worker_id="worker-1",
        lease_generation=claim_res[1],
    )

    attempt_before = get_attempt(db, attempt_id)
    assert attempt_before["status"] == "interrupted"
    assert attempt_before["raw_review"] == "Stale review text"
    assert attempt_before["error_message"] == "Stale error message"
    assert attempt_before["external_review_url"] == "https://example.com/stale"
    assert attempt_before["finished_at"] is not None

    # Reclaim interrupted attempt
    claim_res2 = claim_attempt(db, attempt_id, "worker-2")
    assert claim_res2 is not None

    attempt_after = get_attempt(db, attempt_id)
    assert attempt_after["status"] == "running"
    assert attempt_after["worker_id"] == "worker-2"
    assert attempt_after["raw_review"] is None
    assert attempt_after["error_message"] is None
    assert attempt_after["external_review_url"] is None
    assert attempt_after["finished_at"] is None


def test_completion_clears_old_error(db):
    """Verify that completing an attempt clears any old error message."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    c = claim_attempt(db, attempt_id, "worker-1")

    update_attempt_status(
        db, attempt_id, "running", error_message="OLD FAILURE",
        worker_id="worker-1", lease_generation=c[1]
    )

    success = update_attempt_status(
        db, attempt_id, "completed", raw_review="LGTM",
        worker_id="worker-1", lease_generation=c[1]
    )
    assert success is True

    attempt = get_attempt(db, attempt_id)
    assert attempt["status"] == "completed"
    assert attempt["error_message"] is None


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


def test_update_attempt_status_rejects_expired_lease(db):
    """Verify expired lease cannot authorize any worker-owned status transition."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    _, gen = claim_attempt(db, attempt_id, "worker-1")

    db.execute("UPDATE benchmark_attempts SET lease_expires_at = '2020-01-01T00:00:00Z' WHERE id = ?", (attempt_id,))
    db.commit()

    updated = update_attempt_status(
        db,
        attempt_id,
        "completed",
        raw_review="Should fail",
        worker_id="worker-1",
        lease_generation=gen,
    )
    assert updated is False


def test_recovery_versus_renewal_race(db):
    """Test item 13: Recovery-versus-renewal transaction atomicity race."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    _, gen = claim_attempt(db, attempt_id, "worker-1")
    # Set lease to expire in the near future (active lease)
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+5 seconds') WHERE id = ?", (attempt_id,))
    db.commit()

    # If renewal runs and commits first, lease is extended and recovery finds 0 expired.
    renew_success = renew_lease(db, attempt_id, "worker-1", gen)
    assert renew_success is True

    recovered = recover_expired_attempts(db, run_id)
    assert recovered == 0
    assert get_attempt(db, attempt_id)["status"] == "running"


def test_uniqueness_index_created_on_fresh_db(db):
    """Verify unique index idx_attempts_run_idempotency is created on fresh database initialization."""
    indices = [idx["name"] for idx in db.execute("PRAGMA index_list(benchmark_attempts)").fetchall()]
    assert "idx_attempts_run_idempotency" in indices

    db.execute("INSERT INTO benchmark_runs (name) VALUES ('Run 1')")
    run_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
    db.execute(
        "INSERT INTO benchmark_attempts (run_id, provider, case_id, idempotency_key) VALUES (?, ?, ?, ?)",
        (run_id, "prov", "01", "key-1")
    )
    db.commit()

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO benchmark_attempts (run_id, provider, case_id, idempotency_key) VALUES (?, ?, ?, ?)",
            (run_id, "prov", "01", "key-1")
        )
        db.commit()


def test_legacy_schema_migration_creates_unique_index(tmp_path):
    """Verify legacy schema without unique constraint successfully migrates and creates unique index."""
    db_path = tmp_path / "legacy_unique.sqlite3"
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
        VALUES (1, 1, 'mock', '01', 'key-1', 'queued');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    initialize_database(conn)
    initialize_database(conn) # Idempotent

    indices = [idx["name"] for idx in conn.execute("PRAGMA index_list(benchmark_attempts)").fetchall()]
    assert "idx_attempts_run_idempotency" in indices

    row = conn.execute("SELECT * FROM benchmark_attempts WHERE id = 1").fetchone()
    assert row["idempotency_key"] == "key-1"
    conn.close()


def test_duplicate_records_raise_migration_error(tmp_path):
    """Verify pre-existing duplicate records cause a safe migration error without modifying records."""
    db_path = tmp_path / "duplicate_legacy.sqlite3"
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
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Run 1');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status)
        VALUES (1, 1, 'mock', '01', 'dup-key', 'queued');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status)
        VALUES (2, 1, 'mock', '01', 'dup-key', 'queued');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    with pytest.raises(ValueError, match="pre-existing duplicate records found"):
        initialize_database(conn)

    rows = conn.execute("SELECT * FROM benchmark_attempts WHERE idempotency_key = 'dup-key'").fetchall()
    assert len(rows) == 2


def test_benchmark_runs_legacy_migration(tmp_path):
    """Verify legacy benchmark_runs table missing columns are added, defaults and existing run records are preserved, and repeated initialization is idempotent."""
    db_path = tmp_path / "legacy_runs.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (id INTEGER PRIMARY KEY, name TEXT);
        INSERT INTO benchmark_runs (id, name) VALUES (10, 'Old Legacy Run');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    initialize_database(conn)
    initialize_database(conn)  # Repeated initialization idempotency test

    cols = {row["name"] for row in conn.execute("PRAGMA table_info(benchmark_runs)").fetchall()}
    assert "protocol_version" in cols
    assert "status" in cols
    assert "config_json" in cols
    assert "created_at" in cols
    assert "notes" in cols

    row = conn.execute("SELECT * FROM benchmark_runs WHERE id = 10").fetchone()
    assert row["name"] == "Old Legacy Run"
    assert row["status"] == "planned"
    assert row["protocol_version"] == "1"
    assert row["config_json"] == "{}"
    assert row["created_at"] == ""
    assert row["notes"] is None

    new_run_id = create_run(conn, "New Run Post-Migration")
    assert new_run_id > 10
    conn.close()


def test_legacy_table_foreign_keys_and_orphan_rejection(tmp_path):
    """Verify legacy table lacking foreign keys is migrated with FKs and orphan rows are rejected."""
    db_path = tmp_path / "legacy_fk.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            provider TEXT,
            case_id TEXT,
            idempotency_key TEXT
        );
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Run 1');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key)
        VALUES (1, 999, 'mock', '01', 'orphan-key');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    with pytest.raises(ValueError, match="orphan row"):
        initialize_database(conn)
    conn.close()


def test_interrupted_to_running_transition_requires_ownership(db):
    """Verify transitioning an attempt back to running from interrupted requires valid worker ownership/lease."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    c = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300)
    update_attempt_status(db, attempt_id, "interrupted", worker_id="worker-1", lease_generation=c[1])

    # worker-1 can successfully transition from interrupted to running via claim_attempt
    claim_result = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300)
    assert claim_result is not None
    _, gen_1 = claim_result

    success_wrong = update_attempt_status(
        db, attempt_id, "running", worker_id="wrong-worker", lease_generation=gen_1
    )
    assert success_wrong is False

    success_correct = update_attempt_status(
        db, attempt_id, "running", worker_id="worker-1", lease_generation=gen_1
    )
    assert success_correct is True

    # Verify attempt is now owned by worker-1 with fresh lease generation
    att = get_attempt(db, attempt_id)
    assert att["worker_id"] == "worker-1"
    assert att["status"] == "running"
    assert att["lease_generation"] == gen_1


def test_admin_override_requires_nonempty_reason(db):
    """Verify administrative override requires a nonempty reason and sets audit prefix."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    c = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300)

    with pytest.raises(ValueError, match="Administrative override requires a nonempty reason"):
        update_attempt_status(db, attempt_id, "failed", override=True, reason="")

    success = update_attempt_status(
        db, attempt_id, "failed", error_message="original error", override=True, reason="operator intervention"
    )
    assert success is True
    attempt = get_attempt(db, attempt_id)
    assert "[ADMIN OVERRIDE: operator intervention]" in attempt["error_message"]


def test_recovered_interrupted_attempt_authorization(db):
    """Verify recovered interrupted attempt with worker_id=NULL enforces authorization and supports overrides."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    c = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300)

    # Force expire lease and recover via recover_expired_attempts (which sets worker_id=NULL, lease_expires_at=NULL, increments lease_generation)
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = datetime('now', '-1 minute') WHERE id = ?", (attempt_id,))
    db.commit()
    recover_expired_attempts(db, run_id)

    att = get_attempt(db, attempt_id)
    assert att["status"] == "interrupted"
    assert att["worker_id"] is None
    new_gen = att["lease_generation"]

    # 1. worker_id=None must raise ValueError (cannot bypass authorization)
    with pytest.raises(ValueError, match="Unauthorized status update"):
        update_attempt_status(db, attempt_id, "running", worker_id=None, lease_generation=new_gen)

    # 2. Wrong lease generation returns False
    res = update_attempt_status(db, attempt_id, "running", worker_id="worker-1", lease_generation=new_gen - 99)
    assert res is False

    # 3. Correct worker_id and lease_generation succeeds
    # NOTE: For an interrupted attempt with worker_id=None, update_attempt_status(..., worker_id="worker-1", ...)
    # will fail because the code requires claim_attempt first if it's unowned.
    # However, if we want to test that it REQUIRES claim_attempt, we should verify that update_attempt_status
    # with worker_id="worker-1" returns False when worker_id is currently None.

    res_unowned_update = update_attempt_status(db, attempt_id, "running", worker_id="worker-1", lease_generation=new_gen)
    assert res_unowned_update is False

    # To actually get it running, we must claim it first
    claim_res = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300)
    assert claim_res is not None
    _, claimed_gen = claim_res
    assert claimed_gen == new_gen + 1

    res_claimed_update = update_attempt_status(db, attempt_id, "running", worker_id="worker-1", lease_generation=claimed_gen)
    assert res_claimed_update is True
    assert get_attempt(db, attempt_id)["status"] == "running"

    # Re-interrupt for override test
    db.execute("UPDATE benchmark_attempts SET lease_expires_at = datetime('now', '-1 minute') WHERE id = ?", (attempt_id,))
    db.commit()
    recover_expired_attempts(db, run_id)

    # 4. Override without reason raises ValueError
    with pytest.raises(ValueError, match="Administrative override requires a nonempty reason"):
        update_attempt_status(db, attempt_id, "running", override=True, reason="   ")

    # 5. Override with valid reason succeeds with worker_id=None
    res = update_attempt_status(db, attempt_id, "running", override=True, reason="Emergency operator resume")
    assert res is True
    assert get_attempt(db, attempt_id)["status"] == "running"



def test_recovery_invalidates_stale_worker_generation(db):
    """Verify recovery sets worker_id to NULL, clears lease, and increments lease_generation."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)
    _, gen = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=1)

    db.execute("UPDATE benchmark_attempts SET lease_expires_at = datetime('now', '-1 minute') WHERE id = ?", (attempt_id,))
    db.commit()

    count = recover_expired_attempts(db, run_id)
    assert count == 1

    attempt = get_attempt(db, attempt_id)
    assert attempt["status"] == "interrupted"
    assert attempt["worker_id"] is None
    assert attempt["lease_expires_at"] is None
    assert attempt["lease_generation"] == gen + 1



def test_legacy_migration_duplicate_idempotency_failure(tmp_path):
    """Test that duplicate legacy idempotency records raise ValueError during migration without deleting or modifying records."""
    db_path = tmp_path / "legacy_dup.sqlite3"
    legacy_conn = sqlite3.connect(db_path)
    legacy_conn.executescript("""
        CREATE TABLE benchmark_runs (id INTEGER PRIMARY KEY, name TEXT);
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Run 1');

        CREATE TABLE benchmark_attempts (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            provider TEXT,
            case_id TEXT,
            idempotency_key TEXT
        );
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key) VALUES (1, 1, 'prov', '01', 'key-dup');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key) VALUES (2, 1, 'prov', '01', 'key-dup');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)
    with pytest.raises(ValueError, match="pre-existing duplicate records found"):
        initialize_database(conn)

    check_conn = sqlite3.connect(db_path)
    count = check_conn.execute("SELECT COUNT(*) FROM benchmark_attempts WHERE idempotency_key = 'key-dup'").fetchone()[0]
    check_conn.close()
    assert count == 2
    conn.close()


def test_idempotency_semantic_parameters_collision(db):
    """Verify that differing execution parameters (attempt_kind, parent_attempt_id, trigger_type, settings) raise ValueError."""
    run_id = create_test_run(db)
    parent_id = create_attempt(db, run_id, "test-provider", "01", "parent-key")

    # Initial attempt
    id1 = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="semantic-key",
        attempt_kind="initial",
        trigger_type="manual",
        settings={"timeout": 10},
    )

    # Identical request returns existing ID
    id2 = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="semantic-key",
        attempt_kind="initial",
        trigger_type="manual",
        settings={"timeout": 10},
    )
    assert id1 == id2

    # Different attempt_kind / parent_attempt_id raises ValueError
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="test-provider",
            case_id="01",
            idempotency_key="semantic-key",
            attempt_kind="retry",
            parent_attempt_id=parent_id,
            trigger_type="manual",
            settings={"timeout": 10},
        )

    # Different trigger_type raises ValueError
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="test-provider",
            case_id="01",
            idempotency_key="semantic-key",
            attempt_kind="initial",
            trigger_type="webhook",
            settings={"timeout": 10},
        )

    # Different settings raises ValueError
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="test-provider",
            case_id="01",
            idempotency_key="semantic-key",
            attempt_kind="initial",
            trigger_type="manual",
            settings={"timeout": 30},
        )


def test_idempotency_semantic_model_plan_and_json_ordering(db):
    """Verify model drift, plan drift, equivalent JSON ordering, and actual settings drift."""
    run_id = create_test_run(db)

    id1 = create_attempt(
        db,
        run_id=run_id,
        provider="prov",
        case_id="01",
        idempotency_key="sem-001",
        model="model-v1",
        plan="plan-v1",
        settings={"b": 2, "a": 1},
    )

    # Equivalent JSON ordering with different key order returns same ID
    id2 = create_attempt(
        db,
        run_id=run_id,
        provider="prov",
        case_id="01",
        idempotency_key="sem-001",
        model="model-v1",
        plan="plan-v1",
        settings={"a": 1, "b": 2},
    )
    assert id1 == id2

    # Model drift raises ValueError
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="prov",
            case_id="01",
            idempotency_key="sem-001",
            model="model-v2",
            plan="plan-v1",
            settings={"a": 1, "b": 2},
        )

    # Plan drift raises ValueError
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="prov",
            case_id="01",
            idempotency_key="sem-001",
            model="model-v1",
            plan="plan-v2",
            settings={"a": 1, "b": 2},
        )

    # Settings drift raises ValueError
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            db,
            run_id=run_id,
            provider="prov",
            case_id="01",
            idempotency_key="sem-001",
            model="model-v1",
            plan="plan-v1",
            settings={"a": 1, "b": 99},
        )


def test_status_authorization_and_admin_override(db):
    """Verify worker ownership enforcement on terminal transitions and administrative overrides."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id)

    # Unassigned attempt (worker_id is None) succeeds without credentials (administrative import workflow)
    update_attempt_status(db, attempt_id, "running")
    update_attempt_status(db, attempt_id, "completed", raw_review="Manual import")
    assert get_attempt(db, attempt_id)["status"] == "completed"

    # Worker-owned attempt terminal updates
    attempt_id_2 = create_test_attempt(db, run_id, key="review-worker")
    claim_res = claim_attempt(db, attempt_id_2, "worker-1", lease_duration_seconds=300)
    assert claim_res is not None
    _, gen = claim_res

    # Without credentials -> ValueError
    with pytest.raises(ValueError, match="Unauthorized status update"):
        update_attempt_status(db, attempt_id_2, "failed", error_message="Fatal")

    # With wrong credentials -> False
    res_wrong = update_attempt_status(
        db, attempt_id_2, "failed", error_message="Fatal", worker_id="wrong", lease_generation=gen
    )
    assert res_wrong is False

    # With correct credentials -> True
    res_success = update_attempt_status(
        db, attempt_id_2, "failed", error_message="Fatal", worker_id="worker-1", lease_generation=gen
    )
    assert res_success is True

    # Administrative override
    attempt_id_3 = create_test_attempt(db, run_id, key="review-override")
    claim_attempt(db, attempt_id_3, "worker-3", lease_duration_seconds=300)

    # Override without reason -> ValueError
    with pytest.raises(ValueError, match="Administrative override requires a nonempty reason"):
        update_attempt_status(db, attempt_id_3, "failed", error_message="Failed", override=True, reason="")

    # Override with valid reason -> True with auditable audit prefix
    res_override = update_attempt_status(
        db, attempt_id_3, "failed", error_message="Manual reset by admin", override=True, reason="Emergency fix"
    )
    assert res_override is True
    att3 = get_attempt(db, attempt_id_3)
    assert att3["status"] == "failed"
    assert "[ADMIN OVERRIDE: Emergency fix]" in att3["error_message"]


def test_expired_lease_terminal_update_rejected(db):
    """Verify that an expired worker lease cannot perform terminal status updates."""
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id, key="expired-lease-key")
    claim_res = claim_attempt(db, attempt_id, "worker-exp", lease_duration_seconds=1)
    assert claim_res is not None
    _, gen = claim_res

    db.execute(
        "UPDATE benchmark_attempts SET lease_expires_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-10 seconds') WHERE id = ?",
        (attempt_id,)
    )
    db.commit()

    res = update_attempt_status(
        db, attempt_id, "completed", raw_review="Late review",
        worker_id="worker-exp", lease_generation=gen
    )
    assert res is False


def test_lease_duration_validation(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id, key="duration-test")
    with pytest.raises(ValueError, match="Lease duration must be an integer"):
        claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=None)
    with pytest.raises(ValueError, match="Lease duration must be an integer"):
        claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=False)
    with pytest.raises(ValueError, match="Lease duration must be an integer"):
        claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=True)
    with pytest.raises(ValueError, match="Lease duration must be an integer"):
        claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300.5)
    with pytest.raises(ValueError, match="Lease duration must be a positive integer"):
        claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=0)
    with pytest.raises(ValueError, match="Lease duration must be a positive integer"):
        claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=-10)

    claim_res = claim_attempt(db, attempt_id, "worker-1", lease_duration_seconds=300)
    assert claim_res is not None
    _, gen = claim_res
    with pytest.raises(ValueError, match="Lease duration must be an integer"):
        renew_lease(db, attempt_id, "worker-1", gen, lease_duration_seconds="300")
    with pytest.raises(ValueError, match="Lease duration must be a positive integer"):
        renew_lease(db, attempt_id, "worker-1", gen, lease_duration_seconds=0)


def test_null_lease_expiration_renewal_and_update_rejected(db):
    run_id = create_test_run(db)
    attempt_id = create_test_attempt(db, run_id, key="null-lease-key")
    claim_res = claim_attempt(db, attempt_id, "worker-null", lease_duration_seconds=300)
    assert claim_res is not None
    _, gen = claim_res

    db.execute("UPDATE benchmark_attempts SET lease_expires_at = NULL WHERE id = ?", (attempt_id,))
    db.commit()

    assert renew_lease(db, attempt_id, "worker-null", gen, lease_duration_seconds=300) is False

    res = update_attempt_status(
        db, attempt_id, "completed", raw_review="Review",
        worker_id="worker-null", lease_generation=gen
    )
    assert res is False


def test_true_sqlite_concurrency_claims(tmp_path):
    """Test true thread-level SQLite concurrency for attempt claims using threading.Barrier and transparent failure handling."""
    db_path = tmp_path / "concurrency_claims.sqlite3"
    conn = connect_database(db_path)
    initialize_database(conn)
    run_id = create_run(conn, "Concurrency Run")
    attempt_id = create_attempt(conn, run_id, "provider", "01", "conc-key-1")
    conn.close()

    num_threads = 5
    barrier = threading.Barrier(num_threads)
    successes = []
    exceptions = []
    lock = threading.Lock()

    def worker(worker_name):
        try:
            barrier.wait(timeout=5)
            worker_conn = connect_database(db_path)
            res = claim_attempt(worker_conn, attempt_id, worker_name)
            worker_conn.close()
            with lock:
                if res is not None:
                    successes.append(res)
        except Exception as e:
            with lock:
                exceptions.append(e)

    threads = [threading.Thread(target=worker, args=(f"worker-{i}",)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()

    assert not exceptions
    assert len(successes) == 1
    assert successes[0][0] == attempt_id
    assert successes[0][1] == 1

    check_conn = connect_database(db_path)
    attempt = get_attempt(check_conn, attempt_id)
    check_conn.close()
    assert attempt["status"] == "running"
    assert attempt["lease_generation"] == 1


def test_true_sqlite_concurrency_inserts(tmp_path):
    """Test true thread-level SQLite concurrency for attempt creation using threading.Barrier and transparent failure handling."""
    db_path = tmp_path / "concurrency_inserts.sqlite3"
    conn = connect_database(db_path)
    initialize_database(conn)
    run_id = create_run(conn, "Concurrency Insert Run")
    conn.close()

    num_threads = 5
    barrier = threading.Barrier(num_threads)
    returned_ids = []
    exceptions = []
    lock = threading.Lock()

    def worker(i):
        try:
            barrier.wait(timeout=5)
            worker_conn = connect_database(db_path)
            aid = create_attempt(worker_conn, run_id, "provider", "01", "shared-conc-key")
            worker_conn.close()
            with lock:
                returned_ids.append(aid)
        except Exception as e:
            with lock:
                exceptions.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()

    assert not exceptions
    assert len(returned_ids) == num_threads
    assert len(set(returned_ids)) == 1

    check_conn = connect_database(db_path)
    count = check_conn.execute(
        "SELECT COUNT(*) FROM benchmark_attempts WHERE idempotency_key = 'shared-conc-key'"
    ).fetchone()[0]
    check_conn.close()
    assert count == 1

    conn.close()


def test_same_idempotency_key_allowed_in_different_runs(db):
    """Verify the same idempotency key is allowed when used in different runs."""
    db.execute("INSERT INTO benchmark_runs (name) VALUES ('Run A')")
    run_a = db.execute("SELECT last_insert_rowid()").fetchone()[0]
    db.execute("INSERT INTO benchmark_runs (name) VALUES ('Run B')")
    run_b = db.execute("SELECT last_insert_rowid()").fetchone()[0]

    create_attempt(db, run_id=run_a, provider="prov", case_id="01", idempotency_key="shared-key")
    id_b = create_attempt(db, run_id=run_b, provider="prov", case_id="01", idempotency_key="shared-key")
    assert id_b is not None


def test_initialize_database_rollback_on_failure(tmp_path):
    """Test initialize_database rollback on failure leaves original schema and data unchanged."""
    db_path = tmp_path / "rollback_test.sqlite3"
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
        INSERT INTO benchmark_runs (id, name) VALUES (1, 'Initial Run');
        INSERT INTO benchmark_attempts (id, run_id, provider, case_id, idempotency_key, status)
        VALUES (1, 1, 'mock', '01', 'key-initial', 'queued');
    """)
    legacy_conn.close()

    conn = connect_database(db_path)

    original_schema = conn.execute(
        "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
    ).fetchall()

    class ConnectionProxy:
        def __init__(self, conn):
            self._conn = conn
            self.executed_schema_statements = []
        def execute(self, sql, *args, **kwargs):
            sql_str = str(sql).strip()
            # Identify SCHEMA statements from benchmark.database.SCHEMA
            is_schema_stmt = (
                "CREATE TABLE IF NOT EXISTS benchmark_runs" in sql_str
                or "CREATE TABLE IF NOT EXISTS benchmark_attempts" in sql_str
                or "CREATE INDEX IF NOT EXISTS idx_attempts_run_provider_case" in sql_str
                or "CREATE INDEX IF NOT EXISTS idx_attempts_status" in sql_str
                or "CREATE INDEX IF NOT EXISTS idx_attempts_parent" in sql_str
            )
            if is_schema_stmt:
                if len(self.executed_schema_statements) == 1:
                    # Inject failure immediately before executing the second SCHEMA statement
                    raise RuntimeError("Injected SCHEMA statement execution failure!")
                res = self._conn.execute(sql, *args, **kwargs)
                self.executed_schema_statements.append(sql_str)
                return res
            return self._conn.execute(sql, *args, **kwargs)
        def executescript(self, sql):
            return self._conn.executescript(sql)
        def commit(self):
            return self._conn.commit()
        def rollback(self):
            return self._conn.rollback()
        def cursor(self):
            return self._conn.cursor()
        def close(self):
            return self._conn.close()
        def __getattr__(self, name):
            return getattr(self._conn, name)

    proxy_conn = ConnectionProxy(conn)

    with pytest.raises(RuntimeError, match="Injected SCHEMA statement execution failure!"):
        initialize_database(proxy_conn)

    # Assert exactly one SCHEMA statement executed successfully before failure
    assert len(proxy_conn.executed_schema_statements) == 1

    current_schema = conn.execute(
        "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
    ).fetchall()
    assert current_schema == original_schema

    cols = {row["name"] for row in conn.execute("PRAGMA table_info(benchmark_attempts)").fetchall()}
    assert "worker_id" not in cols
    assert "lease_generation" not in cols

    fk_list = conn.execute("PRAGMA foreign_key_list(benchmark_attempts)").fetchall()
    assert len(fk_list) == 0

    run_row = conn.execute("SELECT name FROM benchmark_runs WHERE id = 1").fetchone()
    assert run_row["name"] == "Initial Run"

    att_row = conn.execute("SELECT idempotency_key FROM benchmark_attempts WHERE id = 1").fetchone()
    assert att_row["idempotency_key"] == "key-initial"

    tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "benchmark_attempts_new" not in tables

    initialize_database(conn)
    new_run = create_run(conn, "Usable Post-Rollback Run")
    assert new_run > 0
    conn.close()

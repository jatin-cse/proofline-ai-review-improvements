import sqlite3
import pytest
from benchmark.database import initialize_database
from benchmark.ledger import create_run, create_attempt, get_attempt

def test_retry_idempotency_key_collision_fix():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    initialize_database(connection)

    run_id = create_run(connection, "Retry Collision Fix Test")

    # 1. Create initial attempt with an idempotency key
    attempt_1_id = create_attempt(
        connection,
        run_id=run_id,
        provider="test-provider",
        case_id="case-01",
        idempotency_key="key-initial-01",
        attempt_kind="initial"
    )

    # 2. Register a retry attempt for the same case/run with its own unique idempotency key
    attempt_2_id = create_attempt(
        connection,
        run_id=run_id,
        provider="test-provider",
        case_id="case-01",
        idempotency_key="key-retry-01",
        attempt_kind="retry",
        parent_attempt_id=attempt_1_id
    )

    assert attempt_1_id != attempt_2_id

    retry_attempt = get_attempt(connection, attempt_2_id)
    assert retry_attempt["attempt_kind"] == "retry"
    assert retry_attempt["parent_attempt_id"] == attempt_1_id

    # 3. Repeated delivery of the exact same retry idempotency key should return the existing retry attempt
    attempt_2_repeat_id = create_attempt(
        connection,
        run_id=run_id,
        provider="test-provider",
        case_id="case-01",
        idempotency_key="key-retry-01",
        attempt_kind="retry",
        parent_attempt_id=attempt_1_id
    )

    assert attempt_2_repeat_id == attempt_2_id

    # 4. If a retry attempts to reuse an idempotency key belonging to an initial attempt (or vice-versa),
    # it should raise an idempotency key collision error because attempt_kind or parent differs.
    with pytest.raises(ValueError, match="Idempotency key collision"):
        create_attempt(
            connection,
            run_id=run_id,
            provider="test-provider",
            case_id="case-01",
            idempotency_key="key-initial-01", # reusing initial key
            attempt_kind="retry",
            parent_attempt_id=attempt_1_id
        )

    connection.close()

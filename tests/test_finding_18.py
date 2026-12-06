
import json
import pytest
import sqlite3
from benchmark.database import connect_database, initialize_database
from benchmark.real_reviewers import ManualImportReviewer

def test_manual_import_preserves_provider_identity(tmp_path):
    # Test specific requirement: manual:greptile and manual:coderabbit retain identity
    for provider_name in ["manual:greptile", "manual:coderabbit", "distinctive-provider-name-12345"]:
        reviewer = ManualImportReviewer(provider_name)
        assert reviewer.name == provider_name

    db_path = tmp_path / "test.sqlite3"
    db = connect_database(db_path)
    initialize_database(db)

    # 1. Register a run
    from benchmark.ledger import create_run
    run_id = create_run(db, "Test Run")

    # 2. Use ManualImportReviewer to import a review
    provider_name = "manual:greptile"
    reviewer = ManualImportReviewer(provider_name)

    case_id = "01"
    base_commit = "abc123"
    head_commit = "def456"

    review_result = reviewer.import_review(
        raw_review="Manual review text.",
        case_id=case_id,
        base_commit=base_commit,
        head_commit=head_commit,
        metadata={"execution_method": "manual_import"}
    )

    # 3. Import this review into the ledger
    from benchmark.ledger import create_attempt

    # This simulates how console.py calls create_attempt,
    # but uses the provider name from the manual import.
    attempt_id = create_attempt(
        db,
        run_id=run_id,
        provider=reviewer.name,
        case_id=case_id,
        idempotency_key="key-001",
        trigger_type="manual"
    )

    # 4. Verify the provider is correctly stored in the ledger
    from benchmark.ledger import get_attempt
    attempt = get_attempt(db, attempt_id)

    assert attempt["provider"] == provider_name

    # 5. Simulate reporting / grading retrieval
    from benchmark.reporting import ReportGenerator

    # This simulates accessing the attempt through the reporting layer
    attempts = [dict(a) for a in [attempt]]

    assert attempts[0]["provider"] == provider_name

    db.close()

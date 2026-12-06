"""Tests for Finding #20: Markdown Table Links Not Escaped."""

import json
import pytest
from pathlib import Path
from benchmark.reporting import ReportGenerator
from benchmark.database import connect_database, initialize_database
from benchmark.ledger import create_run, create_attempt, update_attempt_status, claim_attempt

def test_markdown_table_escaping_and_pipes(tmp_path):
    db_path = tmp_path / "test_finding_20.sqlite3"
    db = connect_database(db_path)
    initialize_database(db)

    run_id = create_run(db, "Finding 20 Test Run")

    # Attempt with special characters and pipes in URL and text
    attempt_id = create_attempt(
        db,
        run_id=run_id,
        provider="test-provider|pipe",
        case_id="01|case",
        idempotency_key="key-20-1",
    )
    claim_res = claim_attempt(db, attempt_id, "worker-1")
    update_attempt_status(
        db,
        attempt_id,
        "completed",
        external_review_url="https://example.com/path?param=val|pipe&other=(parenthesis)",
        worker_id="worker-1",
        lease_generation=claim_res[1],
    )
    db.close()

    gen = ReportGenerator(db_path=str(db_path))
    output_path = tmp_path / "report_20.md"
    gen.export_report_markdown(run_id, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert r"test-provider\|pipe" in content
    assert r"01\|case" in content
    assert "https://example.com/path?param=val%7Cpipe" in content


def test_markdown_link_text_and_special_chars(tmp_path):
    db_path = tmp_path / "test_finding_20_2.sqlite3"
    db = connect_database(db_path)
    initialize_database(db)

    run_id = create_run(db, "Finding 20 Test Run 2")

    attempt_id = create_attempt(
        db,
        run_id=run_id,
        provider="provider",
        case_id="02",
        idempotency_key="key-20-2",
    )
    claim_res = claim_attempt(db, attempt_id, "worker-1")
    update_attempt_status(
        db,
        attempt_id,
        "completed",
        external_review_url="https://example.com/test?a=1&b=2",
        worker_id="worker-1",
        lease_generation=claim_res[1],
    )
    db.close()

    gen = ReportGenerator(db_path=str(db_path))
    output_path = tmp_path / "report_20_2.md"
    gen.export_report_markdown(run_id, output_path)

    content = output_path.read_text(encoding="utf-8")
    assert "[Review](https://example.com/test?a=1&b=2)" in content

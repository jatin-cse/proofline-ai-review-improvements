"""Tests for the reporting module."""

import json
import os
import tempfile

import pytest

from benchmark.database import connect_database, initialize_database
from benchmark.mock_reviewer import MockReviewer
from benchmark.experiment import ExperimentRunner, ExperimentConfig
from benchmark.reporting import ReportGenerator, print_coverage_table
from benchmark.grading import (
    ReviewerFinding,
    FindingGrade,
    GradedFinding,
    CaseGradingResult,
)


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_reporting.sqlite3")


@pytest.fixture
def run_with_attempts(db_path):
    """Create a run with some completed attempts."""
    runner = ExperimentRunner(db_path=db_path)
    config = ExperimentConfig(run_name="Report Test", provider="mock")

    result = runner.run_experiment(MockReviewer(), config)
    runner.db.close()
    return db_path, result.run_id


def test_report_generator_init(db_path):
    gen = ReportGenerator(db_path=db_path)
    assert gen.db is not None
    gen.db.close()


def test_generate_report(run_with_attempts):
    db_path, run_id = run_with_attempts

    gen = ReportGenerator(db_path=db_path)
    report = gen.generate_report(run_id)

    assert report.run_id == run_id
    assert report.run_name == "Report Test"
    assert report.provider == "mock"
    assert report.total_cases == 8
    assert report.completed_cases == 8
    assert report.failed_cases == 0
    assert len(report.coverage_matrix) == 8
    assert len(report.limitations) > 0
    gen.db.close()


def test_export_report_json(run_with_attempts, tmp_path):
    db_path, run_id = run_with_attempts

    gen = ReportGenerator(db_path=db_path)
    output_path = tmp_path / "report.json"
    gen.export_report_json(run_id, str(output_path))

    assert output_path.exists()

    with open(output_path) as f:
        data = json.load(f)

    assert "run_id" in data
    assert "summary" in data
    assert "coverage_matrix" in data
    assert "limitations" in data
    gen.db.close()


def test_export_report_markdown(run_with_attempts, tmp_path):
    db_path, run_id = run_with_attempts

    gen = ReportGenerator(db_path=db_path)
    output_path = tmp_path / "report.md"
    gen.export_report_markdown(run_id, str(output_path))

    assert output_path.exists()

    content = output_path.read_text()
    assert "Benchmark Experiment Report" in content
    assert "Provider" in content
    assert "mock" in content
    assert "Coverage Matrix" in content
    gen.db.close()


def test_print_coverage_table(run_with_attempts, capsys):
    db_path, run_id = run_with_attempts
    print_coverage_table(run_id, db_path=db_path)

    captured = capsys.readouterr()
    assert "Coverage Matrix" in captured.out
    assert "mock" in captured.out


def test_graded_finding_properties():
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="Some finding",
        title="Finding title",
        description="Finding description",
        severity="high",
    )

    gf = GradedFinding(
        reviewer_finding=rf,
        grade=FindingGrade.CORRECT,
        matched_expected_id="01-01",
        rationale="Matches expected",
        grader="human",
    )

    assert gf.grade == FindingGrade.CORRECT
    assert gf.matched_expected_id == "01-01"


def test_case_grading_result_counts():
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="Finding",
        title="Title",
        description="Description",
        severity="high",
    )

    gf = GradedFinding(
        reviewer_finding=rf,
        grade=FindingGrade.CORRECT,
        rationale="Correct",
    )

    result = CaseGradingResult(
        case_id="01",
        provider="test",
        attempt_id=1,
        graded_findings=[gf],
        total_expected=1,
        total_reviewer_findings=1,
    )

    assert result.correct_count == 1
    assert result.duplicate_count == 0


def test_unattempted_only_case_is_not_counted_as_attempted(db_path):
    connection = connect_database(db_path)
    initialize_database(connection)

    from benchmark.ledger import create_run, create_attempt, update_attempt_status

    run_id = create_run(connection, "Unattempted reporting test")

    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="test-provider",
        case_id="01",
        idempotency_key="unattempted-01",
    )
    update_attempt_status(connection, attempt_id, "unattempted")
    connection.close()

    gen = ReportGenerator(db_path=db_path)
    report = gen.generate_report(run_id)

    assert report.attempted_cases == 0
    assert report.unattempted_cases >= 1
    gen.db.close()

@pytest.mark.parametrize(
    "metadata",
    [
        {"execution_method": "manual_import"},
        {"import_method": "manual"},
    ],
)
def test_manual_import_adds_external_evidence_warning(
    db_path, tmp_path, metadata
):
    from benchmark.ledger import (
        create_run,
        create_attempt,
        update_attempt_status,
    )

    connection = connect_database(db_path)
    initialize_database(connection)

    run_id = create_run(connection, "Manual import reporting test")

    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider="manual:greptile",
        case_id="01",
        idempotency_key="manual-import-01",
    )

    update_attempt_status(connection, attempt_id, "running")
    update_attempt_status(
        connection,
        attempt_id,
        "completed",
        raw_review="Imported external review.",
    )

    connection.execute(
        """
        UPDATE benchmark_attempts
        SET result_metadata_json = ?
        WHERE id = ?
        """,
        (json.dumps(metadata), attempt_id),
    )
    connection.commit()
    connection.close()

    gen = ReportGenerator(db_path=db_path)
    report = gen.generate_report(run_id)

    warning = "manually imported from external evidence"
    assert any(warning in item for item in report.limitations)

    json_path = tmp_path / "manual_import_reporting_test.json"
    markdown_path = tmp_path / "manual_import_reporting_test.md"

    gen.export_report_json(run_id, str(json_path))
    gen.export_report_markdown(run_id, str(markdown_path))

    with open(json_path, encoding="utf-8") as file:
        json_report = json.load(file)

    markdown_report = markdown_path.read_text(encoding="utf-8")

    assert any(
        warning in item for item in json_report["limitations"]
    )
    assert warning in markdown_report

    gen.db.close()


def test_sanitize_csv_value_formula_injection():
    from benchmark.reporting import _sanitize_csv_value
    assert _sanitize_csv_value("=SUM(1,2)") == "'=SUM(1,2)"
    assert _sanitize_csv_value("+123") == "'+123"
    assert _sanitize_csv_value("-123") == "'-123"
    assert _sanitize_csv_value("@SUM") == "'@SUM"
    assert _sanitize_csv_value("\t=cmd") == "'\t=cmd"
    assert _sanitize_csv_value("\r-cmd") == "'\r-cmd"
    # Leading whitespace tests
    assert _sanitize_csv_value("   =cmd") == "'   =cmd"
    assert _sanitize_csv_value("\t +cmd") == "'\t +cmd"
    assert _sanitize_csv_value("  -cmd") == "'  -cmd"
    assert _sanitize_csv_value("   @cmd") == "'   @cmd"
    # Safe values
    assert _sanitize_csv_value("normal text") == "normal text"
    assert _sanitize_csv_value(123) == "123"
    assert _sanitize_csv_value(None) == ""


def test_validate_external_review_url():
    from benchmark.reporting import _validate_external_review_url
    assert _validate_external_review_url("https://example.com/review") == "https://example.com/review"
    assert _validate_external_review_url("http://example.com/review") == "http://example.com/review"
    assert _validate_external_review_url("javascript:alert(1)") is None
    assert _validate_external_review_url("data:text/html,<script>alert(1)</script>") is None
    assert _validate_external_review_url("vbscript:msgbox(1)") is None
    assert _validate_external_review_url("file:///etc/passwd") is None
    assert _validate_external_review_url("not-a-url") is None
    assert _validate_external_review_url(None) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

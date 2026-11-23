"""Tests for the grading system."""

import json
import os
import tempfile

import pytest

from benchmark.grading import (
    GradingEngine,
    GradedFinding,
    ReviewerFinding,
    ExpectedFinding,
    CaseGradingResult,
    FindingGrade,
    create_answer_key_template,
    extract_findings_from_attempt,
)


@pytest.fixture
def answer_key_path(tmp_path):
    """Create a temporary answer key file."""
    key = {
        "01": [
            {
                "finding_id": "01-01",
                "title": "Missing descending order",
                "description": "History query orders by id DESC instead of scheduled_at DESC",
                "severity": "high",
                "location": "reports.py:history",
            }
        ],
        "02": [
            {
                "finding_id": "02-01",
                "title": "Missing content type",
                "description": "Streaming export missing Content-Type header",
                "severity": "medium",
                "location": "reports.py:write_export",
            }
        ],
    }
    path = tmp_path / "answer_key.json"
    with open(path, "w") as f:
        json.dump(key, f)
    return str(path)


def test_grading_engine_loads_answer_key(answer_key_path):
    engine = GradingEngine(answer_key_path)

    expected = engine.get_expected_findings("01")
    assert len(expected) == 1
    assert expected[0].finding_id == "01-01"
    assert expected[0].title == "Missing descending order"
    assert expected[0].severity == "high"

    # Empty case has no expected findings
    assert engine.get_expected_findings("99") == []


def test_grading_correct_finding(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="Missing descending order in history query",
        title="Missing descending order",
        description="History query orders by id DESC instead of scheduled_at DESC",
        severity="high",
    )

    result = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
    )

    assert len(result.graded_findings) == 1
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[0].matched_expected_id == "01-01"


def test_grading_missed_finding(answer_key_path):
    engine = GradingEngine(answer_key_path)

    # No reviewer findings at all
    result = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[],
    )

    assert len(result.graded_findings) == 0
    assert len(result.missed_expected) == 1
    assert result.missed_expected[0].finding_id == "01-01"


def test_grading_duplicate_finding(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf1 = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="Missing descending order",
        title="Missing descending order",
        description="History query orders by id DESC instead of scheduled_at DESC",
        severity="high",
    )
    rf2 = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="Missing descending order again",
        title="Missing descending order again",
        description="History query orders by id DESC instead of scheduled_at DESC",
        severity="high",
    )

    result = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf1, rf2],
    )

    # First should match expected, second should be duplicate
    assert len(result.graded_findings) == 2
    grades = [gf.grade for gf in result.graded_findings]
    assert FindingGrade.CORRECT in grades
    assert FindingGrade.DUPLICATE in grades


def test_grading_unsupported_finding(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="The color scheme is wrong",
        title="Color scheme issue",
        description="The UI color scheme does not match company branding",
        severity="low",
    )

    result = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
    )

    assert len(result.graded_findings) == 1
    assert result.graded_findings[0].grade == FindingGrade.UNSUPPORTED


def test_case_grading_result_properties(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="Missing descending order",
        title="Missing descending order",
        description="History query orders by id DESC instead of scheduled_at DESC",
        severity="high",
    )

    result = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
    )

    assert result.correct_count == 1
    assert result.duplicate_count == 0
    assert result.total_expected == 1
    assert result.total_reviewer_findings == 1


def test_findings_similar():
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="",
        title="Missing validation",
        description="The form does not validate email addresses",
        severity="high",
    )

    ef = ExpectedFinding(
        case_id="01",
        finding_id="01-01",
        title="Missing email validation",
        description="The form does not validate email addresses before submission",
        severity="high",
    )

    engine = GradingEngine("nonexistent.json")
    assert engine._findings_similar(rf, ef) is True


def test_findings_not_similar():
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="",
        title="Color issue",
        description="The button color is wrong",
        severity="low",
    )

    ef = ExpectedFinding(
        case_id="01",
        finding_id="01-01",
        title="Missing email validation",
        description="The form does not validate email addresses before submission",
        severity="high",
    )

    engine = GradingEngine("nonexistent.json")
    assert engine._findings_similar(rf, ef) is False


def test_create_answer_key_template(tmp_path):
    output_path = tmp_path / "template.json"
    create_answer_key_template(str(output_path))

    assert output_path.exists()

    with open(output_path) as f:
        data = json.load(f)

    # Should have all 8 cases
    assert len(data) == 8
    for i in range(1, 9):
        assert f"{i:02d}" in data
        assert len(data[f"{i:02d}"]) > 0


def test_grading_unexpected_valid_finding(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="An undocumented valid observation",
        title="Valid undocumented observation",
        description="A valid point found by reviewer not in answer key",
        severity="medium",
    )

    # Without grading override/unexpected_valid_indices, defaults to UNSUPPORTED
    result_default = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
    )
    assert result_default.graded_findings[0].grade == FindingGrade.UNSUPPORTED
    assert result_default.unexpected_valid_count == 0

    # With human verification as unexpected valid
    result_verified = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        unexpected_valid_indices=[0],
    )
    assert result_verified.graded_findings[0].grade == FindingGrade.UNEXPECTED_VALID
    assert result_verified.unexpected_valid_count == 1
    assert result_verified.correct_count == 0  # Does not increase correct count


def test_grading_finding_grades_override(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf = ReviewerFinding(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        raw_text="Another observation",
        title="Observation",
        description="Observation description",
        severity="low",
    )

    result = engine.grade_findings(
        provider="test-provider",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        finding_grades_override={0: FindingGrade.UNEXPECTED_VALID},
    )
    assert result.graded_findings[0].grade == FindingGrade.UNEXPECTED_VALID


def test_case_grading_result_all_counts(answer_key_path):
    engine = GradingEngine(answer_key_path)

    rf_correct = ReviewerFinding("p", "01", 1, "Missing descending order", "Missing descending order", "History query orders by id DESC instead of scheduled_at DESC", "high")
    rf_unexpected = ReviewerFinding("p", "01", 1, "Valid extra", "Valid extra", "Extra valid note", "low")
    rf_unsupported = ReviewerFinding("p", "01", 1, "Wrong thing", "Wrong", "Nonsense claim", "info")
    rf_dup = ReviewerFinding("p", "01", 1, "Missing descending order dup", "Missing descending order dup", "History query orders by id DESC instead of scheduled_at DESC", "high")

    result = engine.grade_findings(
        provider="test",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf_correct, rf_unexpected, rf_unsupported, rf_dup],
        unexpected_valid_indices=[1],
    )

    assert result.correct_count == 1
    assert result.unexpected_valid_count == 1
    assert result.unsupported_count == 1
    assert result.duplicate_count == 1
    assert len(result.missed_expected) == 0  # 01-01 was matched
    assert result.total_expected == 1
    assert result.total_reviewer_findings == 4


def test_semantic_polarity_rejection(answer_key_path):
    """Test that findings with opposite polarity (negation vs success) do not match despite keyword overlap."""
    engine = GradingEngine(answer_key_path)

    # Expected finding: "History query orders by id DESC instead of scheduled_at DESC" (or in answer_key_path: "History query orders by id DESC instead of scheduled_at DESC")
    # Let's add an explicit ExpectedFinding or use 01-01 from answer_key_path ("History query orders by id DESC instead of scheduled_at DESC")

    # Reviewer finding with opposite polarity / correct assertion
    rf_opposite = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="History query successfully orders by scheduled_at DESC",
        title="History query successfully orders by scheduled_at DESC",
        description="History query successfully orders by scheduled_at DESC",
        severity="high",
    )

    result = engine.grade_findings(
        provider="test",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf_opposite],
    )
    # Should NOT match expected finding 01-01 (which claims failure/missing), so grade should be UNSUPPORTED (or not CORRECT)
    assert result.graded_findings[0].grade != FindingGrade.CORRECT


def test_semantic_polarity_legitimate_paraphrase(answer_key_path):
    """Test that legitimate paraphrases without opposite polarity still match."""
    engine = GradingEngine(answer_key_path)

    rf_paraphrase = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="Missing descending order",
        title="Missing descending order",
        description="History query orders by id DESC instead of scheduled_at DESC",
        severity="high",
    )

    result = engine.grade_findings(
        provider="test",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf_paraphrase],
    )
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[0].matched_expected_id == "01-01"


def test_semantic_polarity_mixed_vocabulary_and_positive_matching(answer_key_path):
    """Test that claims with both negation and success words or positive matching work correctly without false rejections."""
    engine = GradingEngine(answer_key_path)

    # Test positive matching (both positive)
    rf_positive = ReviewerFinding(
        provider="test",
        case_id="02",
        attempt_id=1,
        raw_text="Streaming export missing Content-Type header",
        title="Streaming export missing Content-Type header",
        description="Streaming export endpoint missing Content-Type header",
        severity="medium",
    )
    result_pos = engine.grade_findings(
        provider="test",
        case_id="02",
        attempt_id=1,
        reviewer_findings=[rf_positive],
    )
    assert result_pos.graded_findings[0].grade == FindingGrade.CORRECT
    assert result_pos.graded_findings[0].matched_expected_id == "02-01"


def test_multiline_extraction_complex_structure():
    """Test multiline extraction with top-level bullet, indented continuation, nested bullet, blank line, subsequent continuation, and separate top-level finding."""
    raw_review = """
- Top-level finding issue header
  Indented continuation text before nested bullet.
  - Nested bullet point explaining detail.

  Continuation text after blank line within first finding.

* Second separate top-level finding item.
"""
    attempt = {"raw_review": raw_review, "provider": "mock", "case_id": "01", "id": 1}
    findings = extract_findings_from_attempt(attempt)

    assert len(findings) == 2
    assert "Top-level finding issue header" in findings[0].raw_text
    assert "Indented continuation text" in findings[0].raw_text
    assert "Nested bullet point" in findings[0].raw_text
    assert "Continuation text after blank line" in findings[0].raw_text
    assert "Second separate top-level finding item" in findings[1].raw_text




def test_create_answer_key_template_concurrent_creation_race(tmp_path, monkeypatch):
    dest = tmp_path / "answer_key.json"

    original_link = os.link
    def mock_link(src, dst):
        with open(dst, 'w', encoding='utf-8') as f:
            f.write("concurrent content")
        return original_link(src, dst)

    monkeypatch.setattr(os, "link", mock_link)

    with pytest.raises(FileExistsError):
        create_answer_key_template(dest, force=False)

    assert dest.read_text() == "concurrent content"


def test_create_answer_key_template_with_force(tmp_path):
    dest = tmp_path / "answer_key.json"
    dest.write_text("original content")
    create_answer_key_template(dest, force=True)
    assert dest.read_text() != "original content"
    data = json.loads(dest.read_text())
    assert "01" in data


def test_create_answer_key_template_temp_cleanup(tmp_path):
    dest = tmp_path / "answer_key.json"
    create_answer_key_template(dest, force=False)
    tmp_files = list(tmp_path.glob("answer-key-tmp-*"))
    assert len(tmp_files) == 0

    dest.write_text("exists")
    with pytest.raises(FileExistsError):
        create_answer_key_template(dest, force=False)
    tmp_files = list(tmp_path.glob("answer-key-tmp-*"))
    assert len(tmp_files) == 0


def test_human_verification_workflow(answer_key_path, tmp_path):
    from benchmark.grading import export_review_file, load_human_decisions, extract_findings_from_attempt

    engine = GradingEngine(answer_key_path)

    attempt = {
        "id": 1,
        "case_id": "01",
        "provider": "test-reviewer",
        "raw_review": "- Missing descending order in history query\n- Some unexpected finding",
    }

    findings = extract_findings_from_attempt(attempt)
    assert len(findings) == 2

    export_path = tmp_path / "review_export.json"
    export_review_file(engine, [attempt], export_path)
    assert export_path.exists()

    # Create a decisions file
    decisions_data = {
        "decisions": {
            "1": {
                "0": "correct",
                "1": "unexpected_valid"
            }
        }
    }
    decisions_path = tmp_path / "decisions.json"
    with open(decisions_path, "w") as f:
        json.dump(decisions_data, f)

    completed_dict = {1: findings}
    loaded_overrides = load_human_decisions(decisions_path, completed_dict)

    assert loaded_overrides[1][0] == FindingGrade.CORRECT
    assert loaded_overrides[1][1] == FindingGrade.UNEXPECTED_VALID

    # Test grading with overrides
    result = engine.grade_findings(
        provider="test-reviewer",
        case_id="01",
        attempt_id=1,
        reviewer_findings=findings,
        finding_grades_override=loaded_overrides[1],
    )
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[1].grade == FindingGrade.UNEXPECTED_VALID
    assert result.unexpected_valid_count == 1

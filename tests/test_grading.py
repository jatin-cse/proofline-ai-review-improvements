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
    load_human_decisions,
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


def test_grade_only_override_unmatched_leaves_missed(answer_key_path):
    """Grade-only CORRECT override on an unmatched finding does not consume the unmatched expected finding."""
    engine = GradingEngine(answer_key_path)

    rf = ReviewerFinding(
        provider="test-reviewer",
        case_id="01",
        attempt_id=1,
        raw_text="Completely different wording for the same issue",
        title="Different wording title",
        description="Completely different wording description for history query sorting",
        severity="high",
    )

    # Without override, grading fails to match and counts as unsupported, leaving expected 01-01 missed
    result_default = engine.grade_findings(
        provider="test-reviewer",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
    )
    assert result_default.graded_findings[0].grade == FindingGrade.UNSUPPORTED
    assert len(result_default.missed_expected) == 1

    # With grade-only human override approving it as CORRECT (without explicit expected_id), it must not consume the unmatched expected finding
    result_approved = engine.grade_findings(
        provider="test-reviewer",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        finding_grades_override={0: FindingGrade.CORRECT},
    )
    assert result_approved.graded_findings[0].grade == FindingGrade.CORRECT
    assert result_approved.graded_findings[0].matched_expected_id is None
    assert len(result_approved.missed_expected) == 1
    assert result_approved.missed_expected[0].finding_id == "01-01"


def test_explicit_expected_id_mapping(answer_key_path):
    """Explicit human mapping with expected_id correctly matches a paraphrased finding."""
    engine = GradingEngine(answer_key_path)
    rf = ReviewerFinding(
        provider="test-reviewer",
        case_id="01",
        attempt_id=1,
        raw_text="Completely different wording",
        title="Different wording",
        description="Different wording description",
        severity="high",
    )
    result = engine.grade_findings(
        provider="test-reviewer",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        finding_grades_override={0: {"grade": FindingGrade.CORRECT, "expected_id": "01-01"}},
    )
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[0].matched_expected_id == "01-01"
    assert len(result.missed_expected) == 0


def test_grade_only_override_multiple_expected_does_not_consume_unrelated(tmp_path):
    """Grade-only CORRECT override with multiple unmatched expected findings does not arbitrarily consume an unmatched expected finding."""
    key = {
        "01": [
            {
                "finding_id": "01-01",
                "title": "First issue",
                "description": "Description one",
                "severity": "high",
            },
            {
                "finding_id": "01-02",
                "title": "Second issue",
                "description": "Description two",
                "severity": "medium",
            }
        ]
    }
    path = tmp_path / "multi_answer_key.json"
    with open(path, "w") as f:
        json.dump(key, f)

    engine = GradingEngine(path)
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="Totally unrelated observation",
        title="Unrelated observation",
        description="Unrelated observation description",
        severity="low",
    )

    # Grade-only CORRECT override when len(unmatched_expected) > 1 should not consume any expected finding
    result = engine.grade_findings(
        provider="test",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        finding_grades_override={0: FindingGrade.CORRECT},
    )
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[0].matched_expected_id is None
    assert len(result.missed_expected) == 2


def test_duplicate_expected_id_mapping_raises_error(answer_key_path):
    """Duplicate expected_id mappings across different reviewer findings raise ValueError."""
    engine = GradingEngine(answer_key_path)
    rf1 = ReviewerFinding("p", "01", 1, "Finding 1", "Title 1", "Desc 1", "high")
    rf2 = ReviewerFinding("p", "01", 1, "Finding 2", "Title 2", "Desc 2", "high")

    with pytest.raises(ValueError, match="already been matched"):
        engine.grade_findings(
            provider="p",
            case_id="01",
            attempt_id=1,
            reviewer_findings=[rf1, rf2],
            finding_grades_override={
                0: {"grade": FindingGrade.CORRECT, "expected_id": "01-01"},
                1: {"grade": FindingGrade.CORRECT, "expected_id": "01-01"},
            },
        )


def test_invalid_expected_id_raises_error(answer_key_path):
    """Invalid/non-existent expected_id raises ValueError."""
    engine = GradingEngine(answer_key_path)
    rf = ReviewerFinding("p", "01", 1, "Finding", "Title", "Desc", "high")

    with pytest.raises(ValueError, match="Invalid expected_id"):
        engine.grade_findings(
            provider="p",
            case_id="01",
            attempt_id=1,
            reviewer_findings=[rf],
            finding_grades_override={
                0: {"grade": FindingGrade.CORRECT, "expected_id": "99-99"}
            },
        )


def test_grade_only_override_single_expected_does_not_consume_unrelated(answer_key_path):
    """One expected finding plus an unrelated grade-only CORRECT override leaves the expected finding missed."""
    engine = GradingEngine(answer_key_path)
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="Totally unrelated claim about color",
        title="Color issue",
        description="The button color is wrong",
        severity="low",
    )
    # Grade-only CORRECT override without automatic match must NOT consume the single remaining expected finding
    result = engine.grade_findings(
        provider="test",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        finding_grades_override={0: FindingGrade.CORRECT},
    )
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[0].matched_expected_id is None
    assert len(result.missed_expected) == 1
    assert result.missed_expected[0].finding_id == "01-01"


def test_auto_matched_correct_override_retains_match(answer_key_path):
    """One expected finding plus a genuinely auto-matched CORRECT override still produces a match."""
    engine = GradingEngine(answer_key_path)
    rf = ReviewerFinding(
        provider="test",
        case_id="01",
        attempt_id=1,
        raw_text="Missing descending order",
        title="Missing descending order",
        description="History query orders by id DESC instead of scheduled_at DESC",
        severity="high",
    )
    # Genuinely auto-matched, plus grade-only CORRECT override
    result = engine.grade_findings(
        provider="test",
        case_id="01",
        attempt_id=1,
        reviewer_findings=[rf],
        finding_grades_override={0: FindingGrade.CORRECT},
    )
    assert result.graded_findings[0].grade == FindingGrade.CORRECT
    assert result.graded_findings[0].matched_expected_id == "01-01"
    assert len(result.missed_expected) == 0


def test_load_human_decisions_list_format_multiple_attempts(answer_key_path, tmp_path):
    """Multiple list-format decisions for the same and different attempts load and validate correctly."""
    engine = GradingEngine(answer_key_path)
    attempt1 = {"id": 1, "case_id": "01", "provider": "p1", "raw_review": "- Finding A"}
    attempt2 = {"id": 2, "case_id": "02", "provider": "p2", "raw_review": "- Finding B"}
    findings_dict = {
        1: extract_findings_from_attempt(attempt1),
        2: extract_findings_from_attempt(attempt2),
    }

    decisions_list = [
        {"attempt_id": 1, "finding_index": 0, "grade": "correct", "expected_id": "01-01"},
        {"attempt_id": 2, "finding_index": 0, "grade": "unexpected_valid"}
    ]
    decisions_path = tmp_path / "decisions_list.json"
    with open(decisions_path, "w") as f:
        json.dump(decisions_list, f)

    loaded = load_human_decisions(decisions_path, findings_dict)
    assert 1 in loaded
    assert 2 in loaded
    assert loaded[1][0]["grade"] == FindingGrade.CORRECT
    assert loaded[1][0]["expected_id"] == "01-01"
    assert loaded[2][0] == FindingGrade.UNEXPECTED_VALID


def test_semantic_polarity_false_match_rejections(answer_key_path):
    """Semantic polarity checks correctly reject false matches with opposite directional polarity."""
    engine = GradingEngine(answer_key_path)

    # 1. “Vulnerability fixed” vs “Vulnerability still present” → False
    ef1 = ExpectedFinding("01", "01-01", "Vulnerability fixed", "The SQL injection vulnerability in search query has been fixed", "high")
    rf1 = ReviewerFinding("p", "01", 1, "Raw text", "Vulnerability still present", "The SQL injection vulnerability in search query is still present", "high")
    assert engine._findings_similar(rf1, ef1) is False

    # 2. “Vulnerability is fixed” vs “Vulnerability is not fixed” → False
    ef2 = ExpectedFinding("01", "01-01", "Vulnerability is fixed", "The SQL injection vulnerability in search query is fixed", "high")
    rf2 = ReviewerFinding("p", "01", 1, "Raw text", "Vulnerability is not fixed", "The SQL injection vulnerability in search query is not fixed", "high")
    assert engine._findings_similar(rf2, ef2) is False

    # 3. “Not only vulnerable” vs “vulnerable” → should not be rejected by polarity alone
    ef3 = ExpectedFinding("01", "01-01", "Vulnerable search query", "The SQL injection search query is vulnerable", "high")
    rf3 = ReviewerFinding("p", "01", 1, "Raw text", "Not only vulnerable", "The SQL injection search query is not only vulnerable", "high")
    assert engine._findings_similar(rf3, ef3) is True

    # 4. “Without fixing the vulnerability” vs “vulnerability fixed” → False
    ef4 = ExpectedFinding("01", "01-01", "Vulnerability fixed", "The SQL injection vulnerability in search query is fixed", "high")
    rf4 = ReviewerFinding("p", "01", 1, "Raw text", "Without fixing vulnerability", "Without fixing the SQL injection vulnerability in search query", "high")
    assert engine._findings_similar(rf4, ef4) is False

    # 5. “Vulnerable” vs “safely parameterized” → False
    ef5 = ExpectedFinding("01", "01-01", "Vulnerable parameter", "The SQL injection search query parameter is vulnerable", "high")
    rf5 = ReviewerFinding("p", "01", 1, "Raw text", "Safely parameterized", "The SQL injection search query parameter is safely parameterized", "high")
    assert engine._findings_similar(rf5, ef5) is False

    # 6. “Missing authentication” vs “authentication properly enforced” → False
    ef6 = ExpectedFinding("01", "01-01", "Missing authentication", "Authentication is missing on API endpoint route", "high")
    rf6 = ReviewerFinding("p", "01", 1, "Raw text", "Authentication enforced", "Authentication is properly enforced on API endpoint route", "high")
    assert engine._findings_similar(rf6, ef6) is False

    # 7. Existing compatible findings → True
    ef7 = ExpectedFinding("01", "01-01", "Missing descending order in history query", "History query orders by id DESC instead of scheduled_at DESC", "high")
    rf7 = ReviewerFinding("p", "01", 1, "Raw text", "Missing descending order", "History query orders by id DESC instead of scheduled_at DESC", "high")
    assert engine._findings_similar(rf7, ef7) is True

    # 8. Existing negation-versus-success regression → False
    ef8 = ExpectedFinding("01", "01-01", "Correct sorting", "Sorting works correctly", "high")
    rf8 = ReviewerFinding("p", "01", 1, "Raw text", "Sorting fails", "Sorting fails to order correctly", "high")
    assert engine._findings_similar(rf8, ef8) is False


def test_semantic_polarity_finding_14_regressions(answer_key_path):
    """Finding #14: directional polarity (not keyword overlap) decides these pairs.

    Every description shares at least three meaningful keywords with its counterpart,
    so a True/False result is attributable to polarity rather than overlap scoring.
    """
    engine = GradingEngine(answer_key_path)

    def rf(text: str) -> ReviewerFinding:
        return ReviewerFinding("p", "01", 1, "Raw text", text, text, "high")

    def ef(text: str) -> ExpectedFinding:
        return ExpectedFinding("01", "01-01", text, text, "high")

    # Mandatory Case 1: Reviewer identifies same flaw alongside unrelated success clause → True
    assert engine._findings_similar(
        rf("Authentication is missing on the endpoint, but the session token is valid."),
        ef("Authentication is missing on the endpoint."),
    ) is True

    # Mandatory Case 2: Reviewer flaw contradicts expected success on the same property → False
    assert engine._findings_similar(
        rf("Authentication is missing on the endpoint API route, but the session token is valid."),
        ef("Authentication is properly enforced on the endpoint API route."),
    ) is False

    # Mandatory Case 3: Reviewer identifies vulnerability alongside unrelated escaping success clause → True
    assert engine._findings_similar(
        rf("The SQL query is vulnerable to injection, but its output is properly escaped."),
        ef("The SQL query is vulnerable to injection."),
    ) is True

    # Mandatory Case 4: Reviewer self-contradicts on the same property vs expected success → False
    assert engine._findings_similar(
        rf("Authentication is missing, but authentication is properly enforced."),
        ef("Authentication is properly enforced."),
    ) is False

    # Additional tests: clause ordering and punctuation
    assert engine._findings_similar(
        rf("The session token is valid, but authentication is missing on the endpoint."),
        ef("Authentication is missing on the endpoint."),
    ) is True

    # 1. "not safely parameterized" (flaw) vs "safely parameterized" (secure) → False
    assert engine._findings_similar(
        rf("The query is not safely parameterized"),
        ef("The query is safely parameterized"),
    ) is False

    # 2. "no longer present" (secure) vs "still present" (flaw) → opposite polarity.
    assert engine._findings_similar(
        rf("The SQL injection vulnerability in the search query is no longer present."),
        ef("The SQL injection vulnerability in the search query is still present."),
    ) is False

    # 3. "never resolved" (flaw) vs "successfully resolved" (secure) → False
    assert engine._findings_similar(
        rf("The vulnerability was never resolved"),
        ef("The vulnerability was successfully resolved"),
    ) is False

    # 4. "remains unfixed" (flaw) vs "has been fixed" (secure) → False
    assert engine._findings_similar(
        rf("The vulnerability remains unfixed"),
        ef("The vulnerability has been fixed"),
    ) is False

    # 5. "not only vulnerable ... exposed" (flaw) vs "vulnerable and exposed" (flaw) → True
    assert engine._findings_similar(
        rf("The system is not only vulnerable but also exposed"),
        ef("The system is vulnerable and exposed"),
    ) is True

    # 6. "not fixed, but the workaround works" must not be classified secure just because
    #    a later clause contains the success word "works" → stays flaw, so vs a purely
    #    positive remediation assertion (secure) the result is False.
    assert engine._findings_similar(
        rf("The vulnerability is not fixed, but the workaround works"),
        ef("The vulnerability is fixed and the remediation works"),
    ) is False

    # Issue 1 & 2 Refinements: Generic subject overlap & empty subject fallback tests

    # 1. Generic shared subject ("query") across different contexts.
    #    Must NOT be rejected solely because of "query".
    #    In this case, it's False due to polarity (flaw vs secure).
    assert engine._findings_similar(
        rf("The SQL query is vulnerable to injection."),
        ef("The query timeout is properly handled."),
    ) is False

    # 2. Generic shared subject ("endpoint") across different security properties.
    #    Must NOT be rejected solely because of "endpoint".
    #    In this case, it's False due to polarity (flaw vs secure).
    assert engine._findings_similar(
        rf("Authentication is missing on the endpoint."),
        ef("Rate limiting is properly handled on the endpoint."),
    ) is False

    # 3. Genuine same-property contradiction on endpoint / authentication still correctly returns False.
    assert engine._findings_similar(
        rf("Authentication is missing on the endpoint."),
        ef("Authentication is properly enforced on the endpoint."),
    ) is False

    # 4. Empty or unknown subject footprint does not establish an automatic contradiction.
    #    If polarities match and overlap is sufficient, it should match.
    assert engine._findings_similar(
        rf("Vulnerable."),
        ef("Successfully mitigated."),
    ) is False

    # Finding #15 — Prevent Introductory Text and “No Issues Found” from Being Parsed as Findings

    def test_extract_findings_no_issue_responses(engine):
        from benchmark.grading import ReviewerFinding
        from benchmark.reviewer import ExpectedFinding

        def rf(text: str) -> ReviewerFinding:
            return ReviewerFinding("p", "01", 1, "Raw text", text, text, "high")

        # 1. "No issues found" -> zero findings
        assert len(engine.extract_findings_from_attempt({"raw_review": "No issues found"})) == 0

        # 2. "Here is my report: No issues found" -> zero findings
        assert len(engine.extract_findings_from_attempt({"raw_review": "Here is my report: No issues found"})) == 0

        # 3. "No vulnerabilities were detected." -> zero findings
        assert len(engine.extract_findings_from_attempt({"raw_review": "No vulnerabilities were detected."})) == 0

        # 4. Introductory text followed by a valid bullet finding -> exactly one finding
        findings = engine.extract_findings_from_attempt({
            "raw_review": "I have completed the review.\n- The SQL query is vulnerable."
        })
        assert len(findings) == 1
        assert "The SQL query is vulnerable." in findings[0].title

        # 5. Multiple valid findings following introductory text -> all findings extracted
        findings = engine.extract_findings_from_attempt({
            "raw_review": "Review Summary:\n- Issue 1\n- Issue 2"
        })
        assert len(findings) == 2

        # 6. A legitimate finding whose description contains "no issues" -> preserved
        findings = engine.extract_findings_from_attempt({
            "raw_review": "- The system handles no issues with the input."
        })
        assert len(findings) == 1
        assert "no issues" in findings[0].description.lower()

        # 7. Existing unstructured legitimate finding behavior -> preserved
        findings = engine.extract_findings_from_attempt({
            "raw_review": "The server crashes on large requests."
        })
        assert len(findings) == 1
        assert findings[0].description == "The server crashes on large requests."

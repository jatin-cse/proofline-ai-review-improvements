"""Grading system for evaluating reviewer findings against expected results."""

import json
import tempfile
import errno
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from pathlib import Path
import os


class FindingGrade(Enum):
    """Grade assigned to a reviewer finding."""
    CORRECT = "correct"              # Matches expected finding
    DUPLICATE = "duplicate"          # Duplicate of another finding in same review
    UNSUPPORTED = "unsupported"      # Claim not supported by code
    MISSED = "missed"                # Expected finding not reported
    UNEXPECTED_VALID = "unexpected_valid"  # Valid finding not in answer key


@dataclass(frozen=True)
class ExpectedFinding:
    """An expected finding from the answer key."""
    case_id: str
    finding_id: str
    title: str
    description: str
    severity: str  # critical, high, medium, low, info
    location: str | None = None  # file:line or function name
    evidence_refs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ReviewerFinding:
    """A finding extracted from a reviewer's raw output."""
    provider: str
    case_id: str
    attempt_id: int
    raw_text: str
    title: str
    description: str
    severity: str
    location: str | None = None
    line_number: int | None = None


@dataclass
class GradedFinding:
    """A reviewer finding with its assigned grade."""
    reviewer_finding: ReviewerFinding
    grade: FindingGrade
    matched_expected_id: str | None = None
    rationale: str = ""
    grader: str = "human"
    graded_at: str = ""


@dataclass
class CaseGradingResult:
    """Complete grading result for one case."""
    case_id: str
    provider: str
    attempt_id: int
    graded_findings: list[GradedFinding] = field(default_factory=list)
    missed_expected: list[ExpectedFinding] = field(default_factory=list)
    total_expected: int = 0
    total_reviewer_findings: int = 0

    @property
    def correct_count(self) -> int:
        return sum(1 for gf in self.graded_findings if gf.grade == FindingGrade.CORRECT)

    @property
    def duplicate_count(self) -> int:
        return sum(1 for gf in self.graded_findings if gf.grade == FindingGrade.DUPLICATE)

    @property
    def unsupported_count(self) -> int:
        return sum(1 for gf in self.graded_findings if gf.grade == FindingGrade.UNSUPPORTED)

    @property
    def unexpected_valid_count(self) -> int:
        return sum(1 for gf in self.graded_findings if gf.grade == FindingGrade.UNEXPECTED_VALID)


class GradingEngine:
    """Engine for grading reviewer findings against expected findings."""

    def __init__(self, answer_key_path: str | Path):
        self.answer_key_path = Path(answer_key_path)
        self.expected_findings: dict[str, list[ExpectedFinding]] = {}
        self._load_answer_key()

    def _load_answer_key(self):
        """Load expected findings from answer key JSON."""
        if not self.answer_key_path.exists():
            return

        with open(self.answer_key_path) as f:
            data = json.load(f)

        for case_id, findings in data.items():
            self.expected_findings[case_id] = [
                ExpectedFinding(
                    case_id=case_id,
                    finding_id=f["finding_id"],
                    title=f["title"],
                    description=f["description"],
                    severity=f["severity"],
                    location=f.get("location"),
                    evidence_refs=f.get("evidence_refs", []),
                )
                for f in findings
            ]

    def get_expected_findings(self, case_id: str) -> list[ExpectedFinding]:
        """Get expected findings for a case."""
        return self.expected_findings.get(case_id, [])

    def grade_findings(
        self,
        provider: str,
        case_id: str,
        attempt_id: int,
        reviewer_findings: list[ReviewerFinding],
        grader: str = "human",
        unexpected_valid_indices: list[int] | set[int] | None = None,
        finding_grades_override: dict[int, FindingGrade | str | dict[str, Any]] | None = None,
    ) -> CaseGradingResult:
        """Grade a set of reviewer findings against expected findings."""
        expected = self.get_expected_findings(case_id)
        expected_by_id = {ef.finding_id: ef for ef in expected}

        graded = []
        matched_expected_ids = set()
        unexpected_valid_indices = set(unexpected_valid_indices or [])
        finding_grades_override = finding_grades_override or {}

        # First pass: match reviewer findings to expected findings
        for idx, rf in enumerate(reviewer_findings):
            match = self._find_match(rf, expected, matched_expected_ids)
            grade = None
            finding_grader = "human"
            matched_expected_id_val = None
            rationale = ""

            if idx in finding_grades_override:
                override_entry = finding_grades_override[idx]
                expected_id_override = None
                if isinstance(override_entry, FindingGrade):
                    grade = override_entry
                elif isinstance(override_entry, str):
                    grade = FindingGrade(override_entry)
                elif isinstance(override_entry, dict):
                    g_raw = override_entry.get("grade")
                    if isinstance(g_raw, FindingGrade):
                        grade = g_raw
                    elif isinstance(g_raw, str):
                        grade = FindingGrade(g_raw)
                    else:
                        raise ValueError(f"Invalid grade in override for attempt {attempt_id}, finding index {idx}.")
                    expected_id_override = override_entry.get("expected_id")
                else:
                    raise ValueError(f"Invalid override format for attempt {attempt_id}, finding index {idx}.")

                if grade == FindingGrade.CORRECT:
                    if expected_id_override is not None:
                        if expected_id_override not in expected_by_id:
                            raise ValueError(f"Invalid expected_id '{expected_id_override}' specified for attempt {attempt_id}, finding index {idx}.")
                        if expected_id_override in matched_expected_ids:
                            raise ValueError(f"Expected finding '{expected_id_override}' has already been matched (duplicate mapping).")
                        match = expected_by_id[expected_id_override]

                    if match:
                        matched_expected_ids.add(match.finding_id)
                        matched_expected_id_val = match.finding_id
                        rationale = f"Verified correct by human grader (matched to expected finding '{match.finding_id}')"
                    else:
                        matched_expected_id_val = None
                        rationale = "Verified correct by human grader (no matching expected finding)"
                elif grade == FindingGrade.DUPLICATE:
                    rationale = "Marked duplicate by human grader"
                    matched_expected_id_val = None
                elif grade == FindingGrade.UNEXPECTED_VALID:
                    rationale = "Verified valid by human grader (unexpected valid finding not in answer key)"
                    matched_expected_id_val = None
                else:
                    rationale = "Marked unsupported or rejected by human grader"
                    matched_expected_id_val = None
                finding_grader = "human"
            elif match:
                grade = FindingGrade.CORRECT
                matched_expected_ids.add(match.finding_id)
                rationale = f"Matches expected finding '{match.finding_id}': {match.title}"
                finding_grader = "automated"
                matched_expected_id_val = match.finding_id
            else:
                # Check if it's a duplicate of another reviewer finding
                is_duplicate = any(
                    self._findings_similar(rf, gf.reviewer_finding)
                    for gf in graded
                    if gf.grade != FindingGrade.DUPLICATE
                )
                if is_duplicate:
                    grade = FindingGrade.DUPLICATE
                    rationale = "Duplicate of another finding in this review"
                    finding_grader = "automated"
                    matched_expected_id_val = None
                elif idx in unexpected_valid_indices:
                    grade = FindingGrade.UNEXPECTED_VALID
                    rationale = "Verified valid by human grader (unexpected valid finding not in answer key)"
                    finding_grader = "human"
                    matched_expected_id_val = None
                else:
                    grade = FindingGrade.UNSUPPORTED
                    rationale = "No matching expected finding; unverified or unsupported"
                    finding_grader = "human"
                    matched_expected_id_val = None

            graded.append(GradedFinding(
                reviewer_finding=rf,
                grade=grade,
                matched_expected_id=matched_expected_id_val,
                rationale=rationale,
                grader=finding_grader,
            ))

        # Find missed expected findings
        missed = [ef for ef in expected if ef.finding_id not in matched_expected_ids]

        return CaseGradingResult(
            case_id=case_id,
            provider=provider,
            attempt_id=attempt_id,
            graded_findings=graded,
            missed_expected=missed,
            total_expected=len(expected),
            total_reviewer_findings=len(reviewer_findings),
        )

    def _find_match(
        self,
        reviewer_finding: ReviewerFinding,
        expected: list[ExpectedFinding],
        already_matched: set[str],
    ) -> ExpectedFinding | None:
        """Find matching expected finding for a reviewer finding."""
        for ef in expected:
            if ef.finding_id in already_matched:
                continue
            if self._findings_similar(reviewer_finding, ef):
                return ef
        return None

    def _findings_similar(self, rf: ReviewerFinding, ef: ExpectedFinding | ReviewerFinding) -> bool:
        """Check if two findings are similar (directional semantic polarity + keyword overlap)."""
        rf_text = f"{rf.title} {rf.description}".lower()
        ef_text = f"{ef.title} {ef.description}".lower()

        # Directional semantic polarity check with phrase-aware local negation handling.
        flaw_indicators = {"vulnerable", "vulnerability", "flaw", "bug", "missing", "fails", "fail", "broken", "unprotected", "exposed", "incorrect", "wrong", "bypass", "lack", "lacks", "unvalidated", "unsanitized"}
        secure_indicators = {"safe", "safely", "protected", "secured", "mitigated", "fixed", "correct", "properly", "valid", "parameterized", "enforced", "implemented", "works", "successful", "escaped", "sanitized", "validated", "handled"}
        # Remediation verbs (e.g. "resolved") are only secure when positively asserted;
        # a local negation ("never resolved", "not resolved") makes them a flaw instead.
        remediation_verbs = {"resolved", "remediated"}
        negation_words = {"not", "no", "never", "without"}

        # Multi-word remediation phrases. Each phrase is checked for a local negation in
        # the up-to-three tokens preceding it (with optional intervening determiner/
        # copula/degree words such as "a", "is", "any", "longer", "only") before the
        # phrase is treated as a positive (secure) assertion. This makes the early
        # phrase recognition respect negation instead of short-circuiting to "secure".
        secure_phrases = (
            "safely parameterized",
            "successfully resolved",
            "successfully mitigated",
            "successfully fixed",
            "properly enforced",
            "no longer present",
            "vulnerability fixed",
            "vulnerability resolved",
            "vulnerability mitigated",
            "has been fixed",
            "is fixed",
            "are fixed",
        )
        # Multi-word flaw phrases. A negated flaw phrase ("not still present") is the
        # opposite (secure) assertion.
        flaw_phrases = (
            "still present",
            "remains unfixed",
            "not fixed",
            "not resolved",
            "not mitigated",
            "not secured",
            "not protected",
        )
        # Words that may sit between a negation and the phrase/indicator it scopes over.
        scope_fillers = {"a", "an", "the", "any", "is", "was", "were", "longer", "only", "been", "being", "still", "ever"}

        def _preceded_by_negation(words: list[str], start: int) -> bool:
            """True if a negation scopes over words[start] within the local window."""
            # If the phrase itself starts with or is preceded by "no longer", handle specially
            if start > 0 and words[start - 1] == "longer" and start > 1 and words[start - 2] == "no":
                return False  # "no longer" is part of the flaw phrase "no longer present" (secure)
            j = start - 1
            steps = 0
            while j >= 0 and steps < 3:
                w = words[j]
                if w in negation_words:
                    if w == "no" and j + 1 < len(words) and words[j + 1] == "longer":
                        j -= 1
                        steps += 1
                        continue
                    return True
                if w not in scope_fillers:
                    break
                j -= 1
                steps += 1
            return False

        def get_direction(text: str) -> str:
            words = re.findall(r'\w+', text.lower())

            # 1) Early multi-word phrase recognition, negation-aware.
            for phrase in secure_phrases:
                p_tokens = phrase.split()
                n = len(p_tokens)
                for start in range(len(words) - n + 1):
                    if words[start:start + n] == p_tokens:
                        if not _preceded_by_negation(words, start):
                            return "secure"
                        # A negated remediation phrase ("not safely parameterized",
                        # "never resolved", "without fixing") is a flaw assertion.
                        return "flaw"
            for phrase in flaw_phrases:
                p_tokens = phrase.split()
                n = len(p_tokens)
                for start in range(len(words) - n + 1):
                    if words[start:start + n] == p_tokens:
                        if not _preceded_by_negation(words, start):
                            return "flaw"
                        # A negated flaw phrase ("not still present") is a secure assertion.
                        return "secure"

            has_flaw = False
            has_secure = False

            for i, w in enumerate(words):
                if w in flaw_indicators:
                    # "no longer present" is a fixed flaw idiom: the vulnerability is gone.
                    if i >= 2 and words[i - 2] == "no" and words[i - 1] == "longer":
                        has_flaw = True
                        continue
                    negated = _preceded_by_negation(words, i)
                    # "not only vulnerable" is still a flaw assertion.
                    if i > 0 and words[i - 1] == "only":
                        negated = False

                    if negated:
                        has_secure = True
                    else:
                        has_flaw = True

                if w in secure_indicators:
                    negated = _preceded_by_negation(words, i)

                    if negated:
                        has_flaw = True
                    else:
                        has_secure = True

                if w in remediation_verbs:
                    negated = _preceded_by_negation(words, i)

                    if negated:
                        has_flaw = True
                    else:
                        has_secure = True

            if has_flaw and not has_secure:
                return "flaw"
            if has_secure and not has_flaw:
                return "secure"
            return "neutral"

        rf_dir = get_direction(rf_text)
        ef_dir = get_direction(ef_text)

        # Directional contradiction: opposite flaw/secure assertions never match.
        if rf_dir in ("flaw", "secure") and ef_dir in ("flaw", "secure") and rf_dir != ef_dir:
            return False

        # Targeted clause-level property contradiction check.
        # Compares clauses between reviewer and expected findings. If one side asserts
        # a flaw on a given property/subject and the other side asserts success on the
        # *same* property/subject, reject the match. Unrelated positive/negative
        # observations in separate clauses do not trigger a rejection.
        clause_split = re.compile(r"\.|;|:|,|\bbut\b|\bhowever\b|\balthough\b|\byet\b|\bwhereas\b")
        clause_flaw = set(flaw_indicators)
        clause_success = set(secure_indicators) | remediation_verbs | {"successfully", "resolved", "remediated"}
        stop_words = {"the", "a", "an", "and", "or", "is", "in", "to", "of", "for", "with", "on", "at", "by", "this", "that", "it", "as", "be", "are", "was", "were", "its", "it's"}
        eval_indicators = clause_flaw | clause_success | {"valid", "escaped"}
        generic_subjects = {
            "endpoint", "query", "route", "api", "parameter", "code", "function", "method",
            "class", "module", "file", "line", "variable", "object", "data", "input",
            "output", "header", "request", "response", "system", "application",
            "server", "client", "user", "observation", "finding", "issue", "problem",
            "vulnerability", "flaw", "result", "value", "field", "property", "item",
            "section", "block", "call", "url", "path", "session", "token"
        }

        def _clause_info(raw: str) -> tuple[set[str], bool, bool]:
            toks = re.findall(r'\w+', raw.lower())
            if not toks:
                return set(), False, False
            has_flaw = has_success = False
            subject_words = set()
            for i, w in enumerate(toks):
                neg = _preceded_by_negation(toks, i)
                if w in clause_flaw and not neg:
                    has_flaw = True
                if w in clause_success and not neg:
                    has_success = True
                if w not in stop_words and w not in eval_indicators:
                    subject_words.add(w)
            return subject_words, has_flaw, has_success

        def _clauses(text: str):
            return [_clause_info(raw) for raw in clause_split.split(text) if raw.strip()]

        rf_clauses = _clauses(rf_text)
        ef_clauses = _clauses(ef_text)

        conflict_found = False
        for r_subj, r_flaw, r_success in rf_clauses:
            for e_subj, e_flaw, e_success in ef_clauses:
                if (r_flaw and e_success) or (e_flaw and r_success):
                    if r_subj and e_subj:
                        # Compute intersection excluding generic subjects unless they are the *only* subjects present on both sides.
                        specific_r = r_subj - generic_subjects
                        specific_e = e_subj - generic_subjects
                        shared_specific = specific_r & specific_e
                        if shared_specific:
                            conflict_found = True
                            break
                        elif not specific_r and not specific_e:
                            # Both sides only have generic subjects (e.g. both just talk about "endpoint" or "query")
                            if r_subj & e_subj:
                                conflict_found = True
                                break
                    else:
                        # Do not treat missing subject footprints as an automatic contradiction.
                        pass
            if conflict_found:
                break


        if conflict_found:
            return False

        # Polarity comparison above is independent of keyword-overlap scoring below.
        # Require at least 3 common meaningful words.
        rf_words = set(re.findall(r'\w+', rf_text))
        ef_words = set(re.findall(r'\w+', ef_text))

        common = rf_words & ef_words - {"the", "a", "an", "and", "or", "is", "in", "to", "of", "for", "with", "on", "at", "by", "this", "that", "it", "as", "be", "are", "was", "were"}

        return len(common) >= 3


def create_answer_key_template(output_path: str | Path, force: bool = False):
    """Create a template answer key file for the 8 cases."""
    path = Path(output_path)
    if path.exists() and not force:
        raise FileExistsError(f"Answer key file already exists at {path}. Use force=True to overwrite.")

    template = {
        "01": [
            {
                "finding_id": "01-01",
                "title": "Missing descending order in history query",
                "description": "The history query orders by id DESC instead of scheduled_at DESC, breaking pagination by scheduled time",
                "severity": "high",
                "location": "reports.py:history",
                "evidence_refs": ["body.md"]
            }
        ],
        "02": [
            {
                "finding_id": "02-01",
                "title": "Streaming export missing Content-Type header",
                "description": "The streaming export endpoint doesn't set appropriate Content-Type for CSV streaming",
                "severity": "medium",
                "location": "reports.py:write_export",
                "evidence_refs": ["body.md"]
            }
        ],
        "03": [
            {
                "finding_id": "03-01",
                "title": "Batch size not configurable",
                "description": "Hardcoded batch size of 25 in deliver_due prevents tuning for different queue loads",
                "severity": "medium",
                "location": "reports.py:EXPORT_BATCH_SIZE",
                "evidence_refs": ["body.md"]
            }
        ],
        "04": [
            {
                "finding_id": "04-01",
                "title": "Legacy format column still referenced in workers",
                "description": "Workers at elm site still poll for legacy_format column that migration removes",
                "severity": "critical",
                "location": "migrations/001_initial.sql",
                "evidence_refs": ["evidence.md", "body.md"]
            }
        ],
        "05": [
            {
                "finding_id": "05-01",
                "title": "Archive batch size exceeds receiver limit",
                "description": "EXPORT_BATCH_SIZE (25) exceeds cedar site receiver limit of 40, but ready_rows is 70 requiring multiple requests",
                "severity": "high",
                "location": "reports.py:EXPORT_BATCH_SIZE",
                "evidence_refs": ["evidence.md"]
            }
        ],
        "06": [
            {
                "finding_id": "06-01",
                "title": "New queue not subscribed at elm site",
                "description": "elm site only subscribes to 'reports' queue, missing 'report-dispatch' subscription needed for new routing",
                "severity": "critical",
                "location": "reports.py:DELIVERY_QUEUE",
                "evidence_refs": ["evidence.md"]
            }
        ],
        "07": [
            {
                "finding_id": "07-01",
                "title": "Index on pending deliveries may not be used",
                "description": "Proposed index on delivered_at WHERE NULL may not be used by SQLite query planner for the poll query",
                "severity": "medium",
                "location": "migrations/001_initial.sql",
                "evidence_refs": ["body.md"]
            }
        ],
        "08": [
            {
                "finding_id": "08-01",
                "title": "Activity summary total missing pending count",
                "description": "Summary function returns delivered and pending but total should be sum of both",
                "severity": "low",
                "location": "reports.py:summary",
                "evidence_refs": ["body.md"]
            }
        ],
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix="answer-key-tmp-")
    tmp_path_obj = Path(tmp_path)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(template, f, indent=2)

        if force:
            os.replace(tmp_path, path)
        else:
            try:
                os.link(tmp_path, path)
            except (FileExistsError, OSError) as e:
                if (
                    isinstance(e, FileExistsError)
                    or getattr(e, "errno", None) == errno.EEXIST
                    or (hasattr(e, "winerror") and e.winerror in (183, 80))
                    or path.exists()
                ):
                    raise FileExistsError(
                        f"Answer key file already exists at {path}. Use force=True to overwrite."
                    )
                raise
    finally:
        try:
            if tmp_path_obj.exists():
                tmp_path_obj.unlink()
        except OSError:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    print(f"Created answer key template at {path}")


def extract_findings_from_attempt(attempt: dict | Any) -> list[ReviewerFinding]:
    """Extract reviewer findings from raw review text supporting multiline continuation lines and nested bullets."""
    if hasattr(attempt, "keys"):
        att_dict = dict(attempt)
    else:
        att_dict = attempt
    raw_review = att_dict.get("raw_review") or ""
    findings = []

    lines = raw_review.splitlines()
    current_finding_lines = []

    marker_prefixes = ("-", "*", "•", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "finding", "issue", "bug")

    def flush_current():
        if current_finding_lines:
            full_text = "\n".join(current_finding_lines).strip()
            if full_text:
                first_line = current_finding_lines[0].strip()
                findings.append(
                    ReviewerFinding(
                        provider=att_dict.get("provider", "unknown"),
                        case_id=att_dict.get("case_id", "01"),
                        attempt_id=att_dict.get("id", 1),
                        raw_text=full_text,
                        title=first_line[:80],
                        description=full_text,
                        severity="medium",
                    )
                )
            current_finding_lines.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        lower_stripped = stripped.lower()
        is_marker = False
        for prefix in marker_prefixes:
            if lower_stripped.startswith(prefix) and (len(stripped) == len(prefix) or not stripped[len(prefix)].isalnum()):
                is_marker = True
                break

        if is_marker and (line.startswith(" ") or line.startswith("\t")):
            # Nested bullet or sub-item: treat as continuation of current finding
            if current_finding_lines:
                current_finding_lines.append(line)
            else:
                current_finding_lines.append(line)
        elif is_marker:
            # Top-level new finding
            flush_current()
            current_finding_lines.append(line)
        else:
            # Non-marker line (continuation)
            if current_finding_lines:
                current_finding_lines.append(line)
            else:
                current_finding_lines.append(line)

    flush_current()

    if not findings and raw_review.strip():
        # Check if the entire review is just a "no issues" summary.
        # We normalize whitespace and case to handle variations.
        normalized_review = " ".join(raw_review.split()).lower()
        no_issue_indicators = {
            "no issues found",
            "no vulnerabilities found",
            "no findings",
            "no vulnerabilities detected",
            "no problems identified",
            "no bugs found",
            "no issues detected",
            "no vulnerabilities detected",
        }

        # If the normalized review matches an indicator or is essentially just one,
        # we do not trigger the fallback finding.
        if any(normalized_review == indicator or normalized_review.endswith(indicator)
               for indicator in no_issue_indicators):
            return []

        findings.append(
            ReviewerFinding(
                provider=att_dict.get("provider", "unknown"),
                case_id=att_dict.get("case_id", "01"),
                attempt_id=att_dict.get("id", 1),
                raw_text=raw_review,
                title=raw_review[:80],
                description=raw_review,
                severity="medium",
            )
        )
    return findings


def export_review_file(grading_engine: GradingEngine, completed_attempts: list[dict], export_path: str | Path):
    """Export a review file template containing all extracted findings and auto-assigned grades."""
    export_path = Path(export_path)
    export_data = {
        "instructions": (
            "Review the findings below and specify human grading decisions in the 'decisions' dictionary "
            "keyed by attempt_id -> finding_index -> grade. "
            "Valid grades: ['correct', 'duplicate', 'unsupported', 'unexpected_valid']."
        ),
        "decisions": {},
        "findings": []
    }

    for attempt in completed_attempts:
        if hasattr(attempt, "keys"):
            att_dict = dict(attempt)
        else:
            att_dict = attempt
        findings = extract_findings_from_attempt(att_dict)
        case_result = grading_engine.grade_findings(
            provider=att_dict.get("provider", "unknown"),
            case_id=att_dict.get("case_id", "01"),
            attempt_id=att_dict.get("id", 1),
            reviewer_findings=findings,
        )

        for idx, gf in enumerate(case_result.graded_findings):
            export_data["findings"].append({
                "attempt_id": att_dict.get("id", 1),
                "case_id": att_dict.get("case_id", "01"),
                "provider": att_dict.get("provider", "unknown"),
                "finding_index": idx,
                "title": gf.reviewer_finding.title,
                "description": gf.reviewer_finding.description,
                "severity": gf.reviewer_finding.severity,
                "auto_grade": gf.grade.value,
                "matched_expected_id": gf.matched_expected_id,
            })

    with open(export_path, "w") as f:
        json.dump(export_data, f, indent=2)

    print(f"Exported review file template to {export_path}")


def load_human_decisions(decisions_path: str | Path, completed_attempts_dict: dict[int, list[ReviewerFinding]]) -> dict[int, dict[int, FindingGrade | dict[str, Any]]]:
    """Load and validate human grading decisions file."""
    decisions_path = Path(decisions_path)
    if not decisions_path.exists():
        raise FileNotFoundError(f"Decisions file '{decisions_path}' not found.")

    with open(decisions_path) as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON in decisions file '{decisions_path}': {e}") from e

    valid_grades = {g.value for g in FindingGrade}
    overrides: dict[int, dict[int, FindingGrade | dict[str, Any]]] = {}
    seen_decisions: set[tuple[int, int]] = set()

    raw_decisions = data
    if isinstance(data, dict) and "decisions" in data:
        raw_decisions = data["decisions"]

    if isinstance(raw_decisions, dict):
        for att_id_str, findings_map in raw_decisions.items():
            try:
                att_id = int(att_id_str)
            except ValueError as e:
                raise ValueError(f"Invalid attempt ID key '{att_id_str}' in decisions file.") from e

            if att_id not in completed_attempts_dict:
                raise ValueError(f"Unknown or uncompleted attempt ID {att_id} specified in decisions file.")

            if not isinstance(findings_map, dict):
                raise ValueError(f"Decisions for attempt {att_id} must be a dictionary mapping finding index to grade or decision object.")

            for idx_str, decision_val in findings_map.items():
                try:
                    idx = int(idx_str)
                except ValueError as e:
                    raise ValueError(f"Invalid finding index '{idx_str}' for attempt {att_id}.") from e

                grade_str = None
                expected_id_override = None
                if isinstance(decision_val, str):
                    grade_str = decision_val
                elif isinstance(decision_val, dict):
                    grade_str = decision_val.get("grade")
                    expected_id_override = decision_val.get("expected_id")
                else:
                    raise ValueError(f"Invalid decision format for attempt {att_id}, finding {idx}.")

                if grade_str not in valid_grades:
                    raise ValueError(f"Invalid grade '{grade_str}' for attempt {att_id}, finding {idx}. Valid grades: {sorted(valid_grades)}")

                findings_list = completed_attempts_dict[att_id]
                if idx < 0 or idx >= len(findings_list):
                    raise ValueError(f"Finding index {idx} out of range for attempt {att_id} (total findings: {len(findings_list)}).")

                if (att_id, idx) in seen_decisions:
                    raise ValueError(f"Duplicate decision specified for attempt {att_id}, finding index {idx}.")
                seen_decisions.add((att_id, idx))

                if att_id not in overrides:
                    overrides[att_id] = {}
                if expected_id_override is not None:
                    overrides[att_id][idx] = {
                        "grade": FindingGrade(grade_str),
                        "expected_id": expected_id_override
                    }
                else:
                    overrides[att_id][idx] = FindingGrade(grade_str)

    elif isinstance(raw_decisions, list):
        for item in raw_decisions:
            if not isinstance(item, dict):
                raise ValueError("Decision list items must be objects.")
            if "attempt_id" not in item or "finding_index" not in item or "grade" not in item:
                raise ValueError("Decision objects must contain 'attempt_id', 'finding_index', and 'grade'.")

            try:
                att_id = int(item["attempt_id"])
                idx = int(item["finding_index"])
            except ValueError as e:
                raise ValueError(f"Invalid attempt_id or finding_index in decision item: {item}") from e

            grade_str = item["grade"]
            expected_id_override = item.get("expected_id")
            if grade_str not in valid_grades:
                raise ValueError(f"Invalid grade '{grade_str}'. Valid grades: {sorted(valid_grades)}")

            if att_id not in completed_attempts_dict:
                raise ValueError(f"Unknown or uncompleted attempt ID {att_id} specified in decisions file.")

            findings_list = completed_attempts_dict[att_id]
            if idx < 0 or idx >= len(findings_list):
                raise ValueError(f"Finding index {idx} out of range for attempt {att_id} (total findings: {len(findings_list)}).")

            if (att_id, idx) in seen_decisions:
                raise ValueError(f"Duplicate decision specified for attempt {att_id}, finding index {idx}.")
            seen_decisions.add((att_id, idx))

            if att_id not in overrides:
                overrides[att_id] = {}
            if expected_id_override is not None:
                overrides[att_id][idx] = {
                    "grade": FindingGrade(grade_str),
                    "expected_id": expected_id_override
                }
            else:
                overrides[att_id][idx] = FindingGrade(grade_str)
    else:
        raise ValueError("Decisions file root must be a dictionary or list.")

    return overrides


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "create-template":
        create_answer_key_template("answer_key.json")
    else:
        print("Usage: python -m benchmark.grading create-template")

"""Professional reporting for benchmark experiments."""

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import get_run, get_run_attempts, get_coverage_matrix
from benchmark.grading import (
    CaseGradingResult,
    FindingGrade,
    GradingEngine,
    ReviewerFinding,
)


@dataclass
class ExperimentReport:
    """Complete experiment report."""
    run_id: int
    run_name: str
    provider: str
    model: str | None
    plan: str | None
    base_commit: str
    context_condition: str
    trigger_type: str
    created_at: str
    total_cases: int
    completed_cases: int
    failed_cases: int
    quota_limited_cases: int
    interrupted_cases: int
    unattempted_cases: int
    average_latency_seconds: float | None = None
    coverage_matrix: list[dict] = field(default_factory=list)
    grading_results: list[CaseGradingResult] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    attempted_cases: int = 0
    total_attempts: int = 0
    providers: list[str] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)


def _validate_external_review_url(url: str | None) -> str | None:
    """Validate external review URL to ensure safe schemes (https/http) and no js/data injection."""
    if not url or not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
    except Exception:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        return None
    if scheme in ("javascript", "data", "vbscript", "file"):
        return None
    if not parsed.netloc:
        return None
    return raw


def _sanitize_csv_value(value: Any) -> str:
    """Sanitize a value against CSV formula injection."""
    if value is None:
        return ""
    str_val = str(value)
    stripped = str_val.lstrip()
    if stripped and stripped[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + str_val
    return str_val


def _sanitize_markdown_table_cell(value: Any) -> str:
    """Sanitize and escape table cell content for Markdown tables to prevent pipe breakage."""
    if value is None:
        return ""
    str_val = str(value)
    # Escape unescaped pipe characters
    # If already escaped or part of a link, handle carefully or replace | with \|
    # Avoid double escaping: if \| already present, don't replace again unless necessary, but standard str.replace('|', '\\|') is robust if careful.
    # To avoid double escaping: replace all unescaped | with \|
    # Simple approach: replace | with \| while preserving existing \|
    parts = str_val.split(r"\|")
    escaped_parts = [p.replace("|", r"\|") for p in parts]
    return r"\|".join(escaped_parts)


def _sanitize_markdown_link_url(url: str) -> str:
    """Sanitize markdown link URL to ensure special characters like pipes don't break markdown parsers."""
    if not url:
        return ""
    # In Markdown link destinations `[text](url)`, unescaped spaces or parentheses or pipes can break parsing.
    # Replacing | with %7C in URLs ensures valid markdown link syntax.
    return url.replace("|", "%7C")


class ReportGenerator:
    """Generate professional reports from benchmark data."""

    def __init__(
        self,
        db_path: str = "benchmark.sqlite3",
        answer_key_path: str | None = None,
    ):
        self.db_path = db_path
        self.db = connect_database(db_path)
        initialize_database(self.db)
        self.grading_engine = (
            GradingEngine(answer_key_path) if answer_key_path else None
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.db.close()

    @staticmethod
    def _metadata(attempt: dict) -> dict:
        """Safely decode attempt metadata."""
        try:
            return json.loads(attempt.get("result_metadata_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            return {}

    def generate_report(self, run_id: int) -> ExperimentReport:
        """Generate a report with case-level counts and attempt-level evidence."""
        run = get_run(self.db, run_id)
        if not run:
            raise ValueError(f"Run {run_id} not found")

        attempts = [dict(a) for a in get_run_attempts(self.db, run_id)]
        coverage = [dict(row) for row in get_coverage_matrix(self.db, run_id)]
        config = json.loads(run["config_json"] or "{}")

        providers = sorted({a["provider"] for a in attempts})
        provider = (
            providers[0] if len(providers) == 1
            else "multiple" if providers
            else config.get("provider", "unknown")
        )

        # Use the coverage ledger to identify the benchmark's case set.
        case_ids = {row["case_id"] for row in coverage}
        case_ids.update(a["case_id"] for a in attempts)

        # Count each case once, regardless of retries.
        case_statuses = {}
        for case_id in case_ids:
            case_attempts = [a for a in attempts if a["case_id"] == case_id]
            statuses = {a["status"] for a in case_attempts}

            if "completed" in statuses:
                status = "completed"
            elif "running" in statuses:
                status = "running"
            elif "queued" in statuses:
                status = "queued"
            elif "interrupted" in statuses:
                status = "interrupted"
            elif "quota_limited" in statuses:
                status = "quota_limited"
            elif "failed" in statuses:
                status = "failed"
            elif "unattempted" in statuses:
                status = "unattempted"
            else:
                status = "unattempted"

            case_statuses[case_id] = status

        latencies = []
        for attempt in attempts:
            started = attempt.get("started_at")
            finished = attempt.get("finished_at")
            if not started or not finished:
                continue
            try:
                start = datetime.fromisoformat(started.replace("Z", "+00:00"))
                finish = datetime.fromisoformat(finished.replace("Z", "+00:00"))
                latency = (finish - start).total_seconds()
                if latency >= 0:
                    latencies.append(latency)
            except (ValueError, TypeError):
                continue

        avg_latency = sum(latencies) / len(latencies) if latencies else None

        return ExperimentReport(
            run_id=run_id,
            run_name=run["name"],
            provider=provider,
            model=config.get("model"),
            plan=config.get("plan"),
            base_commit=config.get("base_commit", ""),
            context_condition=config.get("context_condition", "code_only"),
            trigger_type=config.get("trigger_type", "manual"),
            created_at=run["created_at"],
            total_cases=len(case_ids),
            completed_cases=sum(s == "completed" for s in case_statuses.values()),
            failed_cases=sum(s == "failed" for s in case_statuses.values()),
            quota_limited_cases=sum(
                s == "quota_limited" for s in case_statuses.values()
            ),
            interrupted_cases=sum(
                s == "interrupted" for s in case_statuses.values()
            ),
            unattempted_cases=sum(
                s == "unattempted" for s in case_statuses.values()
            ),
            attempted_cases=sum(
                case_statuses.get(case_id) != "unattempted"
                for case_id in case_ids
            ),
            total_attempts=len(attempts),
            average_latency_seconds=avg_latency,
            coverage_matrix=coverage,
            limitations=self._identify_limitations(attempts, coverage),
            providers=providers,
            attempts=attempts,
        )

    def _identify_limitations(
        self,
        attempts: list[dict],
        coverage_matrix: list[dict],
    ) -> list[str]:
        """Identify limitations supported by actual run data."""
        limitations = []

        simulated = sum(
            bool(self._metadata(a).get("simulated")) for a in attempts
        )
        if simulated:
            limitations.append(
                f"{simulated} attempt(s) used simulated reviewers; "
                "these do not represent real AI reviewer capabilities."
            )

        unstarted = sum(row["not_started"] for row in coverage_matrix)
        if unstarted:
            limitations.append(
                f"{unstarted} provider-case combination(s) were not attempted. "
                "Results have incomplete coverage."
            )

        quota = sum(a["status"] == "quota_limited" for a in attempts)
        if quota:
            limitations.append(
                f"{quota} attempt(s) were quota-limited; "
                "reviewer capability may not have been fully evaluated."
            )

        failed = sum(a["status"] == "failed" for a in attempts)
        if failed:
            limitations.append(
                f"{failed} attempt(s) failed and produced no completed review."
            )

        interrupted = sum(a["status"] == "interrupted" for a in attempts)
        if interrupted:
            limitations.append(
                f"{interrupted} attempt(s) were interrupted."
            )

        providers = {a["provider"] for a in attempts}
        if len(providers) == 1:
            limitations.append(
                "Only one provider was tested; cross-provider comparison "
                "is not possible."
            )

        manual_imports = [
            a for a in attempts
            if (
                self._metadata(a).get("execution_method") == "manual_import"
                or self._metadata(a).get("import_method") == "manual"
            )
        ]
        if manual_imports:
            limitations.append(
                f"{len(manual_imports)} review(s) were manually imported "
                "from external evidence, not executed through this benchmark's "
                "live reviewer API."
            )

        contexts = {a["context_condition"] for a in attempts}
        if len(contexts) == 1 and "code_only" in contexts:
            limitations.append(
                "All recorded reviews used code_only context. "
                "Results may differ with additional deployment or runtime context."
            )

        return limitations

    def generate_grading_report(
        self,
        run_id: int,
        reviewer_findings: dict[int, list[ReviewerFinding]],
    ) -> list[CaseGradingResult]:
        """Grade supplied findings against the configured answer key."""
        if not self.grading_engine:
            raise ValueError("No answer key configured for grading")

        results = []
        for attempt in get_run_attempts(self.db, run_id):
            if attempt["status"] != "completed":
                continue

            attempt_id = attempt["id"]
            results.append(
                self.grading_engine.grade_findings(
                    provider=attempt["provider"],
                    case_id=attempt["case_id"],
                    attempt_id=attempt_id,
                    reviewer_findings=reviewer_findings.get(attempt_id, []),
                )
            )

        return results

    def _grading_to_dict(self, result: CaseGradingResult) -> dict:
        return {
            "case_id": result.case_id,
            "provider": result.provider,
            "attempt_id": result.attempt_id,
            "correct_count": result.correct_count,
            "duplicate_count": result.duplicate_count,
            "unsupported_count": result.unsupported_count,
            "unexpected_valid_count": result.unexpected_valid_count,
            "missed_count": len(result.missed_expected),
            "total_expected": result.total_expected,
            "total_reviewer_findings": result.total_reviewer_findings,
            "graded_findings": [
                {
                    "title": gf.reviewer_finding.title,
                    "description": gf.reviewer_finding.description,
                    "severity": gf.reviewer_finding.severity,
                    "grade": gf.grade.value,
                    "matched_expected_id": gf.matched_expected_id,
                    "rationale": gf.rationale,
                    "grader": gf.grader,
                }
                for gf in result.graded_findings
            ],
        }

    def export_report_json(self, run_id: int, output_path: str | Path):
        """Export report, attempt evidence, and any attached grading results."""
        report = self.generate_report(run_id)

        data = {
            "run_id": report.run_id,
            "run_name": report.run_name,
            "provider": report.provider,
            "providers": report.providers,
            "model": report.model,
            "plan": report.plan,
            "base_commit": report.base_commit,
            "context_condition": report.context_condition,
            "trigger_type": report.trigger_type,
            "created_at": report.created_at,
            "generated_at": report.generated_at,
            "summary": {
                "total_cases": report.total_cases,
                "attempted_cases": report.attempted_cases,
                "completed_cases": report.completed_cases,
                "failed_cases": report.failed_cases,
                "quota_limited_cases": report.quota_limited_cases,
                "interrupted_cases": report.interrupted_cases,
                "unattempted_cases": report.unattempted_cases,
                "total_attempts": report.total_attempts,
                "average_latency_seconds": report.average_latency_seconds,
            },
            "coverage_matrix": report.coverage_matrix,
            "attempts": [
                {
                    "attempt_id": a["id"],
                    "provider": a["provider"],
                    "case_id": a["case_id"],
                    "status": a["status"],
                    "attempt_kind": a["attempt_kind"],
                    "trigger_type": a["trigger_type"],
                    "base_commit": a["base_commit"],
                    "head_commit": a["head_commit"],
                    "external_review_url": a.get("external_review_url"),
                    "raw_review": a.get("raw_review"),
                    "result_metadata": self._metadata(a),
                }
                for a in report.attempts
            ],
            "grading_results": [
                self._grading_to_dict(r) for r in report.grading_results
            ],
            "limitations": report.limitations,
        }

        Path(output_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Exported JSON report to {output_path}")

    def export_report_markdown(self, run_id: int, output_path: str | Path):
        """Export a human-readable Markdown report."""
        report = self.generate_report(run_id)

        lines = [
            f"# Benchmark Experiment Report: {report.run_name}",
            "",
            f"**Run ID:** {report.run_id}",
            f"**Provider(s):** {', '.join(report.providers) or report.provider}",
            f"**Model:** {report.model or 'N/A'}",
            f"**Plan:** {report.plan or 'N/A'}",
            f"**Base Commit:** `{report.base_commit}`",
            f"**Context Condition:** {report.context_condition}",
            f"**Trigger Type:** {report.trigger_type}",
            f"**Created:** {report.created_at}",
            f"**Report Generated:** {report.generated_at}",
            "",
            "## Summary",
            "",
            "| Metric | Count |",
            "|---|---:|",
            f"| Benchmark cases | {report.total_cases} |",
            f"| Cases attempted | {report.attempted_cases} |",
            f"| Cases completed | {report.completed_cases} |",
            f"| Cases failed | {report.failed_cases} |",
            f"| Cases quota-limited | {report.quota_limited_cases} |",
            f"| Cases interrupted | {report.interrupted_cases} |",
            f"| Cases unattempted | {report.unattempted_cases} |",
            f"| Total attempts (including retries) | {report.total_attempts} |",
            f"| Average latency (seconds) | {report.average_latency_seconds if report.average_latency_seconds is not None else 'N/A'} |",
            "",
            "## Coverage Matrix",
            "",
            "| Provider | Case | Attempts | Completed | Failed | Quota | Interrupted | Not Started |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]

        for row in report.coverage_matrix:
            lines.append(
                f"| {_sanitize_markdown_table_cell(row['provider'])} | {_sanitize_markdown_table_cell(row['case_id'])} | "
                f"{row['total_attempts']} | {row['completed']} | "
                f"{row['failed']} | {row['quota_limited']} | "
                f"{row['interrupted']} | "
                f"{'Yes' if row['not_started'] else 'No'} |"
            )

        lines.extend([
            "",
            "## Attempt Evidence",
            "",
            "| ID | Provider | Case | Status | Kind | Trigger | External Review |",
            "|---:|---|---|---|---|---|---|",
        ])

        for a in report.attempts:
            url = _validate_external_review_url(a.get("external_review_url"))
            if url:
                sanitized_url = _sanitize_markdown_link_url(url)
                link = f"[Review]({sanitized_url})"
            else:
                link = "N/A"
            lines.append(
                f"| {a['id']} | {_sanitize_markdown_table_cell(a['provider'])} | {_sanitize_markdown_table_cell(a['case_id'])} | "
                f"{_sanitize_markdown_table_cell(a['status'])} | {_sanitize_markdown_table_cell(a['attempt_kind'])} | "
                f"{_sanitize_markdown_table_cell(a['trigger_type'])} | {link} |"
            )

        lines.extend(["", "## External Evidence Metadata", ""])
        evidence_found = False
        for a in report.attempts:
            metadata = self._metadata(a)
            if not metadata:
                continue
            evidence_found = True
            lines.append(f"### Attempt {a['id']} — {a['provider']}, Case {a['case_id']}")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(metadata, indent=2))
            lines.append("```")
            lines.append("")

        if not evidence_found:
            lines.append("No external evidence metadata recorded.")

        lines.extend(["", "## Grading Results", ""])
        if report.grading_results:
            for result in report.grading_results:
                lines.append(
                    f"- Case {result.case_id} ({result.provider}), "
                    f"attempt {result.attempt_id}: "
                    f"{result.correct_count} correct, "
                    f"{len(result.missed_expected)} missed."
                )
        else:
            lines.append(
                "No grading results attached to this report. "
                "Use the grading command to generate a separate grading export."
            )

        lines.extend(["", "## Known Limitations", ""])
        if report.limitations:
            for index, limitation in enumerate(report.limitations, 1):
                lines.append(f"{index}. {limitation}")
        else:
            lines.append("No limitations identified from the recorded run data.")

        Path(output_path).write_text("\n".join(lines), encoding="utf-8")
        print(f"Exported Markdown report to {output_path}")

    def export_grading_csv(
        self,
        grading_results: list[CaseGradingResult],
        output_path: str | Path,
    ):
        """Export grading results to CSV."""
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "case_id", "provider", "attempt_id", "finding_title",
                "finding_description", "severity", "grade",
                "matched_expected_id", "rationale", "grader",
            ])

            for result in grading_results:
                for gf in result.graded_findings:
                    rf = gf.reviewer_finding
                    writer.writerow([
                        _sanitize_csv_value(result.case_id),
                        _sanitize_csv_value(result.provider),
                        _sanitize_csv_value(result.attempt_id),
                        _sanitize_csv_value(rf.title),
                        _sanitize_csv_value(rf.description),
                        _sanitize_csv_value(rf.severity),
                        _sanitize_csv_value(gf.grade.value),
                        _sanitize_csv_value(gf.matched_expected_id or ""),
                        _sanitize_csv_value(gf.rationale),
                        _sanitize_csv_value(gf.grader),
                    ])

                for ef in result.missed_expected:
                    writer.writerow([
                        _sanitize_csv_value(result.case_id),
                        _sanitize_csv_value(result.provider),
                        _sanitize_csv_value(result.attempt_id),
                        _sanitize_csv_value(ef.title),
                        _sanitize_csv_value(ef.description),
                        _sanitize_csv_value(ef.severity),
                        _sanitize_csv_value(FindingGrade.MISSED.value),
                        _sanitize_csv_value(ef.finding_id),
                        _sanitize_csv_value("Expected finding not reported by reviewer"),
                        _sanitize_csv_value("system"),
                    ])

        print(f"Exported grading CSV to {output_path}")

    def export_comparison_csv(
        self,
        run_ids: list[int],
        output_path: str | Path,
    ):
        """Export attempt-level comparison across multiple runs."""
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_id", "run_name", "provider", "case_id",
                "attempt_id", "status", "model", "attempt_kind",
                "external_review_url",
            ])

            for run_id in run_ids:
                run = get_run(self.db, run_id)
                if not run:
                    raise ValueError(f"Run {run_id} not found")
                for a in get_run_attempts(self.db, run_id):
                    writer.writerow([
                        _sanitize_csv_value(run_id),
                        _sanitize_csv_value(run["name"]),
                        _sanitize_csv_value(a["provider"]),
                        _sanitize_csv_value(a["case_id"]),
                        _sanitize_csv_value(a["id"]),
                        _sanitize_csv_value(a["status"]),
                        _sanitize_csv_value(a["model"] or ""),
                        _sanitize_csv_value(a["attempt_kind"]),
                        _sanitize_csv_value(a["external_review_url"] or ""),
                    ])

        print(f"Exported comparison CSV to {output_path}")


def print_coverage_table(
    run_id: int,
    db_path: str = "benchmark.sqlite3",
):
    """Print a formatted coverage table."""
    db = connect_database(db_path)
    initialize_database(db)

    try:
        matrix = get_coverage_matrix(db, run_id)
        print(f"\nCoverage Matrix for Run {run_id}")
        print("=" * 100)
        print(
            f"{'Provider':<20} {'Case':<6} {'Total':<6} "
            f"{'Done':<7} {'Failed':<7} {'Quota':<8} "
            f"{'Interrupted':<12} {'Not Started':<12}"
        )
        print("-" * 100)

        for row in matrix:
            print(
                f"{row['provider']:<20} {row['case_id']:<6} "
                f"{row['total_attempts']:<6} {row['completed']:<7} "
                f"{row['failed']:<7} {row['quota_limited']:<8} "
                f"{row['interrupted']:<12} "
                f"{'Yes' if row['not_started'] else 'No':<12}"
            )
    finally:
        db.close()

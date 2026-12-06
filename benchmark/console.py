
"""Command-line interface for the AI reviewer benchmark."""

import argparse
import json
import sys

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import (
    create_run,
    create_attempt,
    get_attempt,
    get_coverage_matrix,
    get_run_attempts,
    update_attempt_status,
)
from benchmark.mock_reviewer import MockReviewer
from benchmark.real_reviewers import create_reviewer_from_env
from benchmark.reviewer import ReviewRequest
from benchmark.runner import run_review
from benchmark.grading import GradingEngine, ReviewerFinding
from benchmark.reporting import ReportGenerator


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Operate the AI reviewer benchmark."
    )

    parser.add_argument(
        "--db",
        default="benchmark.sqlite3",
        help="SQLite database path.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run_parser = subparsers.add_parser(
        "create-run",
        help="Create a benchmark experiment.",
    )
    run_parser.add_argument("--name", required=True)
    run_parser.add_argument("--notes")

    attempt_parser = subparsers.add_parser(
        "add-attempt",
        help="Register a reviewer attempt.",
    )
    attempt_parser.add_argument("--run-id", type=int, required=True)
    attempt_parser.add_argument("--provider", required=True)
    attempt_parser.add_argument("--case-id", required=True)
    attempt_parser.add_argument("--key", required=True)
    attempt_parser.add_argument("--context", default="code_only")
    attempt_parser.add_argument("--base-commit")
    attempt_parser.add_argument("--head-commit")
    attempt_parser.add_argument(
        "--kind",
        choices=["initial", "retry", "repeat"],
        default="initial",
    )
    attempt_parser.add_argument("--parent-id", type=int)
    attempt_parser.add_argument("--trigger", default="manual")
    attempt_parser.add_argument("--model")
    attempt_parser.add_argument("--plan")

    review_parser = subparsers.add_parser(
        "run-review",
        help="Execute a reviewer and record its result.",
    )
    review_parser.add_argument("--run-id", type=int, required=True)
    review_parser.add_argument(
        "--reviewer",
        choices=["mock", "greptile", "coderabbit", "proofline"],
        required=True,
        help="Reviewer implementation to execute.",
    )
    review_parser.add_argument("--case-id", required=True)
    review_parser.add_argument("--repository-path", required=True)
    review_parser.add_argument("--base-commit", required=True)
    review_parser.add_argument("--head-commit", required=True)
    review_parser.add_argument("--key", required=True)
    review_parser.add_argument("--context", default="code_only")
    review_parser.add_argument("--trigger", default="manual")

    status_parser = subparsers.add_parser(
        "set-status",
        help="Update an attempt's status.",
    )
    status_parser.add_argument("--attempt-id", type=int, required=True)
    status_parser.add_argument(
        "--status",
        choices=[
            "queued", "running", "completed", "failed",
            "interrupted", "quota_limited", "unattempted",
        ],
        required=True,
    )
    status_parser.add_argument("--review")
    status_parser.add_argument("--error")
    status_parser.add_argument("--url")
    status_parser.add_argument("--worker-id")
    status_parser.add_argument("--lease-generation", type=int)
    status_parser.add_argument("--override", action="store_true", help="Explicit trusted local operator override (bypasses worker ownership/lease checks for emergency recovery).")
    status_parser.add_argument("--reason", help="Mandatory nonempty audit reason required when using --override.")

    coverage_parser = subparsers.add_parser(
        "coverage",
        help="Display provider and case coverage.",
    )
    coverage_parser.add_argument("--run-id", type=int, required=True)

    list_parser = subparsers.add_parser(
        "list-attempts",
        help="List attempts in a benchmark run.",
    )
    list_parser.add_argument("--run-id", type=int, required=True)

    grading_parser = subparsers.add_parser(
        "grading",
        help="Grade completed attempts in a benchmark run against an answer key.",
    )
    grading_parser.add_argument("--run-id", type=int, required=True)
    grading_parser.add_argument("--answer-key", required=True, help="Path to answer key JSON file.")
    grading_parser.add_argument(
        "--format",
        choices=["json", "summary", "markdown"],
        default="json",
        help="Output format.",
    )
    grading_parser.add_argument("--export-review", help="Path to export review file template.")
    grading_parser.add_argument("--decisions", help="Path to human-edited decisions JSON file.")

    template_parser = subparsers.add_parser(
        "create-answer-key-template",
        help="Create a template answer key file.",
    )
    template_parser.add_argument("--output", required=True, help="Path to output answer key JSON file.")
    template_parser.add_argument("--force", action="store_true", help="Overwrite existing answer key file if it exists.")

    args = parser.parse_args(argv)

    if args.command == "create-answer-key-template":
        from benchmark.grading import create_answer_key_template
        try:
            create_answer_key_template(args.output, force=args.force)
        except FileExistsError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        return 0

    db = connect_database(args.db)

    try:
        initialize_database(db)

        if args.command == "create-run":
            run_id = create_run(
                db,
                args.name,
                notes=args.notes,
            )
            print(f"Created benchmark run: {run_id}")

        elif args.command == "add-attempt":
            attempt_id = create_attempt(
                db,
                run_id=args.run_id,
                provider=args.provider,
                case_id=args.case_id,
                idempotency_key=args.key,
                context_condition=args.context,
                base_commit=args.base_commit,
                head_commit=args.head_commit,
                attempt_kind=args.kind,
                parent_attempt_id=args.parent_id,
                trigger_type=args.trigger,
                model=args.model,
                plan=args.plan,
            )
            print(f"Registered attempt: {attempt_id}")

        elif args.command == "run-review":
            try:
                if args.reviewer == "mock":
                    reviewer = MockReviewer()
                else:
                    reviewer = create_reviewer_from_env(args.reviewer)

                request = ReviewRequest(
                    case_id=args.case_id,
                    repository_path=args.repository_path,
                    base_commit=args.base_commit,
                    head_commit=args.head_commit,
                    context_condition=args.context,
                )

                attempt_id = run_review(
                    connection=db,
                    reviewer=reviewer,
                    run_id=args.run_id,
                    request=request,
                    idempotency_key=args.key,
                    trigger_type=args.trigger,
                )
            except (ValueError, RuntimeError) as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1

            attempt = get_attempt(db, attempt_id)

            metadata = json.loads(
                attempt["result_metadata_json"]
            ) if attempt["result_metadata_json"] else {}

            print(json.dumps(
                {
                    "attempt_id": attempt_id,
                    "run_id": args.run_id,
                    "provider": attempt["provider"],
                    "case_id": attempt["case_id"],
                    "status": attempt["status"],
                    "base_commit": attempt["base_commit"],
                    "head_commit": attempt["head_commit"],
                    "model": attempt["model"],
                    "plan": attempt["plan"],
                    "simulated": metadata.get("simulated", False),
                    "raw_review": attempt["raw_review"],
                    "error": attempt["error_message"],
                    "external_review_url": attempt["external_review_url"],
                },
                indent=2,
            ))

            if attempt["status"] in {"failed", "quota_limited"}:
                return 1

        elif args.command == "set-status":
            try:
                success = update_attempt_status(
                    db,
                    args.attempt_id,
                    args.status,
                    raw_review=args.review,
                    error_message=args.error,
                    external_review_url=args.url,
                    worker_id=args.worker_id,
                    lease_generation=args.lease_generation,
                    override=args.override,
                    reason=args.reason,
                )
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1
            if not success:
                print("Error: Status update rejected due to invalid worker ownership, generation mismatch, or expired lease.", file=sys.stderr)
                return 1
            print(f"Updated attempt {args.attempt_id}: {args.status}")

        elif args.command == "coverage":
            rows = get_coverage_matrix(db, args.run_id)

            if not rows:
                print("No attempts recorded for this run.")
            else:
                print(json.dumps(
                    [dict(row) for row in rows],
                    indent=2,
                ))

        elif args.command == "list-attempts":
            rows = get_run_attempts(db, args.run_id)

            if not rows:
                print("No attempts recorded for this run.")
            else:
                print(json.dumps(
                    [dict(row) for row in rows],
                    indent=2,
                ))

        elif args.command == "create-answer-key-template":
            from benchmark.grading import create_answer_key_template
            try:
                create_answer_key_template(args.output, force=args.force)
            except FileExistsError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1
            return 0

        elif args.command == "grading":
            import os
            from benchmark.ledger import get_run
            from benchmark.grading import (
                extract_findings_from_attempt,
                export_review_file,
                load_human_decisions,
            )

            run = get_run(db, args.run_id)
            if not run:
                print(f"Error: Run {args.run_id} not found.", file=sys.stderr)
                return 1

            if not os.path.exists(args.answer_key):
                print(f"Error: Answer key file '{args.answer_key}' not found.", file=sys.stderr)
                return 1

            try:
                grading_engine = GradingEngine(args.answer_key)
            except Exception as e:
                print(f"Error loading answer key: {e}", file=sys.stderr)
                return 1

            attempts = get_run_attempts(db, args.run_id)
            completed_attempts = [a for a in attempts if a["status"] == "completed"]

            if not completed_attempts:
                print("No completed attempts found to grade.")
                return 0

            if args.export_review:
                try:
                    export_review_file(grading_engine, completed_attempts, args.export_review)
                except Exception as e:
                    print(f"Error exporting review file: {e}", file=sys.stderr)
                    return 1
                return 0

            completed_attempts_dict = {
                attempt["id"]: extract_findings_from_attempt(attempt)
                for attempt in completed_attempts
            }

            human_overrides = {}
            if args.decisions:
                try:
                    human_overrides = load_human_decisions(args.decisions, completed_attempts_dict)
                except Exception as e:
                    print(f"Error loading human decisions: {e}", file=sys.stderr)
                    return 1

            results = []
            for attempt in completed_attempts:
                attempt_id = attempt["id"]
                findings = completed_attempts_dict[attempt_id]
                overrides = human_overrides.get(attempt_id)

                case_result = grading_engine.grade_findings(
                    provider=attempt["provider"],
                    case_id=attempt["case_id"],
                    attempt_id=attempt_id,
                    reviewer_findings=findings,
                    finding_grades_override=overrides,
                )
                results.append(case_result)

            if args.format == "json":
                output_data = [
                    {
                        "case_id": r.case_id,
                        "provider": r.provider,
                        "attempt_id": r.attempt_id,
                        "correct_count": r.correct_count,
                        "duplicate_count": r.duplicate_count,
                        "unsupported_count": r.unsupported_count,
                        "unexpected_valid_count": r.unexpected_valid_count,
                        "missed_count": len(r.missed_expected),
                        "total_expected": r.total_expected,
                        "total_reviewer_findings": r.total_reviewer_findings,
                        "graded_findings": [
                            {
                                "title": gf.reviewer_finding.title,
                                "grade": gf.grade.value,
                                "matched_expected_id": gf.matched_expected_id,
                                "rationale": gf.rationale,
                            }
                            for gf in r.graded_findings
                        ],
                    }
                    for r in results
                ]
                print(json.dumps(output_data, indent=2))
            elif args.format == "summary":
                total_correct = sum(r.correct_count for r in results)
                total_duplicate = sum(r.duplicate_count for r in results)
                total_unsupported = sum(r.unsupported_count for r in results)
                total_unexpected_valid = sum(r.unexpected_valid_count for r in results)
                total_missed = sum(len(r.missed_expected) for r in results)
                total_reviewer_findings = sum(r.total_reviewer_findings for r in results)
                total_expected = sum(r.total_expected for r in results)
                print(f"Grading Summary for Run {args.run_id}:")
                print(f"  Cases Graded: {len(results)}")
                print(f"  Total Reviewer Findings: {total_reviewer_findings}")
                print(f"  Total Expected Findings: {total_expected}")
                print(f"  - Correct Matches: {total_correct}")
                print(f"  - Missed Expected Findings: {total_missed}")
                print(f"  - Unexpected Valid Findings: {total_unexpected_valid}")
                print(f"  - Unsupported Findings: {total_unsupported}")
                print(f"  - Duplicate Findings: {total_duplicate}")
            elif args.format == "markdown":
                print(f"# Grading Results for Run {args.run_id}\n")
                for r in results:
                    print(f"## Case {r.case_id} ({r.provider})")
                    print(f"- Correct Matches: {r.correct_count} / {r.total_expected}")
                    print(f"- Missed Expected Findings: {len(r.missed_expected)}")
                    print(f"- Unexpected Valid Findings: {r.unexpected_valid_count}")
                    print(f"- Unsupported Findings: {r.unsupported_count}")
                    print(f"- Duplicate Findings: {r.duplicate_count}")
                    print(f"- Total findings evaluated: {r.total_reviewer_findings}\n")

            return 0

        return 0

    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())

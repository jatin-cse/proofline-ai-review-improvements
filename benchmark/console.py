
"""Command-line interface for the AI reviewer benchmark."""

import argparse
import json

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
from benchmark.reviewer import ReviewRequest
from benchmark.runner import run_review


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
        choices=["mock"],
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

    args = parser.parse_args(argv)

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
            reviewer = MockReviewer()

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

            attempt = get_attempt(db, attempt_id)

            metadata = json.loads(
                attempt["result_metadata_json"]
            )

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

            if attempt["status"] == "failed":
                return 1

        elif args.command == "set-status":
            update_attempt_status(
                db,
                args.attempt_id,
                args.status,
                raw_review=args.review,
                error_message=args.error,
                external_review_url=args.url,
            )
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

        return 0

    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())

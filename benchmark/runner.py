"""Execute reviewers and record their results in the benchmark ledger."""

import json

from benchmark.ledger import create_attempt, update_attempt_status
from benchmark.reviewer import QuotaExceededError


def run_review(
    connection,
    reviewer,
    run_id,
    request,
    idempotency_key,
    base_commit=None,
    head_commit=None,
    trigger_type="manual",
):
    """Run one reviewer and save its result or failure."""

    # Use the commits from the review request when no overrides are supplied.
    if base_commit is None:
        base_commit = request.base_commit

    if head_commit is None:
        head_commit = request.head_commit

    attempt_id = create_attempt(
        connection,
        run_id=run_id,
        provider=reviewer.name,
        case_id=request.case_id,
        idempotency_key=idempotency_key,
        context_condition=request.context_condition,
        base_commit=base_commit,
        head_commit=head_commit,
        trigger_type=trigger_type,
    )

    attempt = connection.execute(
        "SELECT status FROM benchmark_attempts WHERE id = ?",
        (attempt_id,),
    ).fetchone()

    # Do not execute an attempt that was already recorded.
    if attempt["status"] != "queued":
        return attempt_id

    update_attempt_status(connection, attempt_id, "running")

    try:
        result = reviewer.review(request)

        # Serialize metadata before marking the attempt completed.
        metadata_json = json.dumps(
            result.metadata,
            sort_keys=True,
        )

        connection.execute(
            """
            UPDATE benchmark_attempts
            SET model = COALESCE(?, model),
                plan = COALESCE(?, plan),
                result_metadata_json = ?
            WHERE id = ?
            """,
            (
                result.model,
                result.plan,
                metadata_json,
                attempt_id,
            ),
        )
        connection.commit()

        update_attempt_status(
            connection,
            attempt_id,
            "completed",
            raw_review=result.raw_review,
            external_review_url=result.external_review_url,
        )

    except Exception as error:
        status = "failed"
        if isinstance(error, QuotaExceededError) or "429" in str(error) or "quota" in str(error).lower() or "rate limit" in str(error).lower():
            status = "quota_limited"
        update_attempt_status(
            connection,
            attempt_id,
            status,
            error_message=str(error),
        )

    return attempt_id
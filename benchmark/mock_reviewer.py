
"""A local mock reviewer for testing the benchmark runner."""

from benchmark.reviewer import ReviewRequest, ReviewResult


class MockReviewer:
    """Simulate an AI reviewer without making external API calls."""

    name = "mock"

    def review(self, request: ReviewRequest) -> ReviewResult:
        if not request.case_id:
            raise ValueError("A case ID is required.")

        review_text = (
            f"Mock review for case {request.case_id}\n"
            f"Base commit: {request.base_commit}\n"
            f"Head commit: {request.head_commit}\n"
            "Finding: This is a simulated review, not a real finding."
        )

        return ReviewResult(
            raw_review=review_text,
            model="mock-model",
            plan="local-test",
            metadata={
                "simulated": True,
                "context_condition": request.context_condition,
            },
        )

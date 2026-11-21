
"""Common interface for AI code reviewers."""

from dataclasses import dataclass, field
from typing import Any, Protocol


class QuotaExceededError(RuntimeError):
    """Raised when an AI reviewer hits rate limits or quota exhaustion."""
    pass


@dataclass(frozen=True)
class ReviewRequest:
    """Information a reviewer needs to inspect a code change."""

    case_id: str
    repository_path: str
    base_commit: str
    head_commit: str
    context_condition: str = "code_only"


@dataclass
class ReviewResult:
    """Original review output and metadata returned by a reviewer."""

    raw_review: str
    model: str | None = None
    plan: str | None = None
    external_review_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Reviewer(Protocol):
    """Contract that every reviewer integration must implement."""

    name: str

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Review the requested code change and return the result."""
        ...

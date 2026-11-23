
"""Common interface for AI code reviewers."""

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class QuotaExceededError(RuntimeError):
    """Raised when an AI reviewer hits rate limits or quota exhaustion."""
    pass


def json_default(obj: Any) -> Any:
    """Convert non-serializable objects (like datetime, date, UUID, Path) to JSON-compatible types."""
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    try:
        return str(obj)
    except Exception:
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclass(frozen=True)
class ReviewRequest:
    """Information a reviewer needs to inspect a code change."""

    case_id: str
    repository_path: str
    base_commit: str
    head_commit: str
    context_condition: str = "code_only"
    attempt_id: int | None = None
    attempt_uuid: str | None = None
    evidence_content: str | None = None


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

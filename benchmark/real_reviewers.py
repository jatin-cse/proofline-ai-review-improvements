"""Real AI code reviewer integrations.

This module provides integrations with actual AI code review services.
Each integration must be tested and documented before use.

IMPORTANT:
- Never commit API keys or credentials to source control
- Use environment variables for all secrets
- Mock reviewer is for testing only and must be labelled as simulated
"""

import os
import json
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import tempfile

from benchmark.reviewer import ReviewRequest, ReviewResult, Reviewer, QuotaExceededError


@dataclass
class ReviewerConfig:
    """Configuration for a real reviewer."""
    name: str
    api_key_env: str  # Environment variable name for API key
    base_url: str | None = None
    model: str | None = None
    extra_headers: dict[str, str] = None

    def __post_init__(self):
        if self.extra_headers is None:
            self.extra_headers = {}

    def get_api_key(self) -> str | None:
        """Get API key from environment."""
        return os.environ.get(self.api_key_env)


class BaseRealReviewer(ABC):
    """Base class for real reviewer integrations."""

    def __init__(self, config: ReviewerConfig):
        self.config = config
        self._validate_config()

    @abstractmethod
    def _validate_config(self):
        """Validate that required configuration is present."""
        pass

    @abstractmethod
    def review(self, request: ReviewRequest) -> ReviewResult:
        """Execute the review and return result."""
        pass

    @property
    def name(self) -> str:
        return self.config.name


class ManualImportReviewer(BaseRealReviewer):
    """Adapter for importing reviews from external sources manually.

    This allows you to:
    1. Trigger a review manually in the provider's UI
    2. Copy the review output
    3. Import it into the benchmark via CLI or API

    The imported review is stored with the same schema as automated reviews,
    but marked with attempt_kind='repeat' and a special trigger_type.
    """

    name = "manual-import"

    def __init__(self, provider_name: str):
        config = ReviewerConfig(
            name=provider_name,
            api_key_env="MANUAL_IMPORT_API_KEY",
            model=None,
            extra_headers={}
        )
        super().__init__(config)
        self.provider_name = provider_name
        self._review_storage = {}  # In-memory storage for imported reviews

    def import_review(
        self,
        raw_review: str,
        case_id: str,
        base_commit: str,
        head_commit: str,
        model: str | None = None,
        plan: str | None = None,
        external_review_url: str | None = None,
        metadata: dict | None = None,
    ) -> ReviewResult:
        """Create a ReviewResult from manually imported review text and cache it."""
        result = ReviewResult(
            raw_review=raw_review,
            model=model,
            plan=plan,
            external_review_url=external_review_url,
            metadata={
                **(metadata or {}),
                "imported": True,
                "provider": self.provider_name,
                "import_method": "manual",
                "case_id": case_id,
            },
        )
        self._review_storage[case_id] = result
        return result

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Return pre-imported review for the requested case if available, else raise."""
        if request.case_id in self._review_storage:
            return self._review_storage[request.case_id]
        raise NotImplementedError(
            f"ManualImportReviewer has no imported review for case '{request.case_id}'. "
            "Use import_review() to import a review before running."
        )

    def _validate_config(self):
        # Manual import reviewer doesn't require API keys since it uses imported reviews
        pass


class GreptileReviewer(BaseRealReviewer):
    """Integration with Greptile AI code review.

    Documentation: https://docs.greptile.com/
    Uses the Greptile Query API: POST https://api.greptile.com/v2/query
    Authenticates via Authorization: Bearer <GREPTILE_API_KEY>.

    Note on Base/Head Commits & Limitations:
    Greptile's Query API evaluates natural language queries against indexed repository branches.
    It does not execute raw local git diff extraction directly.
    - Commit-pair limitation: Mentions of base and head commit SHAs in the query prompt
      represent natural-language references, not a verified direct patch diff execution.
      Metadata explicitly sets `commit_diff_verified: False`.
    """

    def _validate_config(self):
        api_key = self.config.get_api_key()
        if not api_key:
            raise ValueError(
                "GREPTILE_API_KEY environment variable not set. "
                "Get an API key from https://greptile.com/dashboard"
            )
        if "\r" in api_key or "\n" in api_key:
            raise ValueError(
                "GREPTILE_API_KEY contains invalid HTTP header characters."
            )
        repo = os.environ.get("GREPTILE_REPOSITORY")
        if not repo or repo == "owner/repo":
            raise ValueError(
                "GREPTILE_REPOSITORY environment variable not set or invalid. "
                "Explicitly configure GREPTILE_REPOSITORY (e.g. 'my-org/my-repo')."
            )
        branch = os.environ.get("GREPTILE_BRANCH")
        if not branch or not isinstance(branch, str) or not branch.strip():
            raise ValueError(
                "GREPTILE_BRANCH environment variable not set or blank. "
                "Explicitly configure GREPTILE_BRANCH (e.g. 'main')."
            )
        github_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GREPTILE_GITHUB_TOKEN")
        if not github_token or not isinstance(github_token, str) or not github_token.strip():
            raise ValueError(
                "GitHub token environment variable (GITHUB_TOKEN or GREPTILE_GITHUB_TOKEN) not set or blank. "
                "Greptile API requires X-GitHub-Token for repository access."
            )

    def _sanitize_error(self, err_str: str, headers: dict) -> str:
        """Centralized error sanitization to redact API keys, Bearer tokens, and GitHub tokens."""
        if not err_str:
            return ""
        sanitized = err_str
        api_key = self.config.get_api_key()
        if api_key:
            sanitized = sanitized.replace(api_key, "[REDACTED]")

        auth_header = headers.get("Authorization")
        if auth_header:
            sanitized = sanitized.replace(auth_header, "[REDACTED]")
            if auth_header.startswith("Bearer "):
                token_part = auth_header[7:]
                if token_part:
                    sanitized = sanitized.replace(token_part, "[REDACTED]")

        gh_token = headers.get("X-GitHub-Token")
        if gh_token:
            sanitized = sanitized.replace(gh_token, "[REDACTED]")

        return sanitized

    def _build_request_payload(self, request: ReviewRequest) -> tuple[str, dict, dict]:
        """Construct the endpoint URL, headers, and payload for Greptile API."""
        api_key = self.config.get_api_key()
        base_url = self.config.base_url or "https://api.greptile.com/v2"
        endpoint = f"{base_url}/query"

        repo_identifier = os.environ.get("GREPTILE_REPOSITORY")
        branch_name = os.environ.get("GREPTILE_BRANCH", "").strip()
        if not branch_name:
            raise ValueError("GREPTILE_BRANCH environment variable is required.")
        github_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GREPTILE_GITHUB_TOKEN")
        if not github_token or not github_token.strip():
            raise ValueError("GitHub token (GITHUB_TOKEN or GREPTILE_GITHUB_TOKEN) is required.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-GitHub-Token": github_token.strip(),
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }

        query_text = (
            f"Review the code changes between commit {request.base_commit} and {request.head_commit}. "
            f"Identify bugs, security vulnerabilities, edge-case flaws, and correctness issues. "
            f"Context mode: {request.context_condition}."
        )

        payload = {
            "messages": [
                {
                    "id": f"query-{request.case_id}",
                    "role": "user",
                    "content": query_text,
                }
            ],
            "repositories": [
                {
                    "remote": "github",
                    "repository": repo_identifier,
                    "branch": branch_name,
                }
            ],
            "sessionId": f"benchmark-{request.case_id}",
            "stream": False,
        }
        return endpoint, headers, payload

    def _parse_response(self, data: Any, request: ReviewRequest, latency_seconds: float) -> ReviewResult:
        """Parse and strictly validate Greptile API response against documented schema."""
        if not isinstance(data, dict):
            raise RuntimeError(f"Greptile API returned non-dictionary JSON response (type: {type(data).__name__})")

        message = data.get("message")
        if not message or not isinstance(message, str) or not message.strip():
            raise RuntimeError("Greptile API response missing, empty, or invalid 'message' field.")

        sources = data.get("sources", [])
        validated_sources = []
        if sources is not None:
            if not isinstance(sources, list):
                raise RuntimeError("Greptile API response 'sources' field must be a list.")
            for src in sources:
                if isinstance(src, dict):
                    validated_sources.append(src)

        metadata = {
            "provider": "greptile",
            "context_condition": request.context_condition,
            "sources_count": len(validated_sources),
            "latency_seconds": latency_seconds,
            "commit_diff_verified": False,
        }

        if "usage" in data and isinstance(data["usage"], dict):
            metadata["usage"] = data["usage"]
        if "cost" in data and isinstance(data["cost"], (int, float)):
            metadata["cost"] = data["cost"]

        model = self.config.model or data.get("model") or "greptile"
        plan = data.get("plan")
        review_url = data.get("review_url") or data.get("url")

        if not isinstance(model, str):
            raise RuntimeError("Greptile API response 'model' must be a string.")
        if plan is not None and not isinstance(plan, str):
            raise RuntimeError("Greptile API response 'plan' must be a string.")
        if review_url is not None and not isinstance(review_url, str):
            raise RuntimeError("Greptile API response review URL must be a string.")

        return ReviewResult(
            raw_review=message.strip(),
            model=model,
            plan=plan,
            external_review_url=review_url,
            metadata=metadata,
        )

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Submit a review request to Greptile API with bounded retries and safe error handling."""
        import requests
        import time

        endpoint, headers, payload = self._build_request_payload(request)

        max_attempts = 3
        backoff_factor = 1.0
        last_exception = None

        for attempt in range(1, max_attempts + 1):
            start_time = time.time()
            try:
                response = requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=120,
                    allow_redirects=False,
                )
                latency_seconds = time.time() - start_time

                if 300 <= response.status_code < 400:
                    raise RuntimeError(
                        f"Greptile API returned an unexpected redirect "
                        f"(HTTP {response.status_code})."
                    )

                if response.status_code == 429:
                    raise QuotaExceededError("Greptile API quota/rate limit exceeded (HTTP 429).")

                if response.status_code in {500, 502, 503, 504}:
                    if attempt < max_attempts:
                        time.sleep(backoff_factor * (2 ** (attempt - 1)))
                        continue
                    response.raise_for_status()

                response.raise_for_status()

                try:
                    data = response.json()
                except ValueError as json_err:
                    raise RuntimeError(f"Greptile API returned malformed JSON response: {json_err}") from json_err

                return self._parse_response(data, request, latency_seconds)

            except QuotaExceededError:
                raise
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.HTTPError, RuntimeError) as e:
                latency_seconds = time.time() - start_time
                status_code = getattr(getattr(e, "response", None), "status_code", None)

                if status_code == 429:
                    raise QuotaExceededError("Greptile API quota/rate limit exceeded (HTTP 429).") from e

                is_transient = (
                    status_code in {500, 502, 503, 504}
                    or isinstance(e, (requests.exceptions.Timeout, requests.exceptions.ConnectionError))
                )
                last_exception = e

                if is_transient and attempt < max_attempts:
                    time.sleep(backoff_factor * (2 ** (attempt - 1)))
                    continue
                else:
                    sanitized_msg = self._sanitize_error(str(e), headers)
                    raise RuntimeError(f"Greptile API error after {attempt} attempt(s): {sanitized_msg}") from e

        if last_exception:
            sanitized_msg = self._sanitize_error(str(last_exception), headers)
            raise RuntimeError(f"Greptile API request failed after {max_attempts} attempts: {sanitized_msg}")
        raise RuntimeError("Greptile API request failed unexpectedly.")


class CodeRabbitReviewer(BaseRealReviewer):
    """Integration adapter for CodeRabbit AI code review.

    Note: CodeRabbit operates as a GitHub App / GitLab bot responding to
    pull request webhooks; it does not offer a public standalone ad-hoc commit
    review REST API.
    To evaluate CodeRabbit reviews in this benchmark, use the manual import adapter:
        `python -m benchmark.console ...` or `ManualImportReviewer('coderabbit')`
    """

    def _validate_config(self):
        api_key = self.config.get_api_key()
        if not api_key:
            raise ValueError(
                "CODERABBIT_API_KEY environment variable not set. "
                "Get an API key from https://app.coderabbit.ai/"
            )

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Direct REST review is unsupported for CodeRabbit."""
        raise NotImplementedError(
            "CodeRabbit does not offer a standalone commit review REST API. "
            "CodeRabbit reviews operate via GitHub pull request webhooks. "
            "To grade or record CodeRabbit reviews, import them using the ManualImportReviewer "
            "(provider 'manual:coderabbit')."
        )


class ProoflineReviewer(BaseRealReviewer):
    """Integration adapter for Proofline hosted code review.

    Note: Proofline does not host an external standalone commit review REST endpoint
    in this starter environment.
    To record and evaluate Proofline reviews in this benchmark, use the manual import adapter:
        `python -m benchmark.console ...` or `ManualImportReviewer('proofline')`
    """

    def _validate_config(self):
        api_key = self.config.get_api_key()
        if not api_key:
            raise ValueError(
                "PROOFLINE_API_KEY environment variable not set. "
                "Get an API key from https://proofline.sh/dashboard"
            )

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Direct REST review is unsupported for Proofline."""
        raise NotImplementedError(
            "Proofline does not offer a public standalone review REST API in this environment. "
            "To grade or benchmark Proofline reviews, obtain them from the dashboard and "
            "import them using the ManualImportReviewer (provider 'manual:proofline')."
        )


def create_reviewer_from_env(provider: str) -> Reviewer:
    """Factory function to create a reviewer from environment configuration.

    Supported providers:
    - mock: MockReviewer (for testing)
    - greptile: GreptileReviewer (requires GREPTILE_API_KEY)
    - coderabbit: CodeRabbitReviewer (requires CODERABBIT_API_KEY)
    - proofline: ProoflineReviewer (requires PROOFLINE_API_KEY)
    - manual:<name>: ManualImportReviewer for importing reviews manually

    Args:
        provider: Provider name, optionally with prefix (e.g., "manual:greptile")

    Returns:
        A Reviewer instance

    Raises:
        ValueError: If provider is unknown or configuration is missing
    """
    if provider == "mock":
        from benchmark.mock_reviewer import MockReviewer
        return MockReviewer()

    if provider.startswith("manual:"):
        provider_name = provider.split(":", 1)[1]
        return ManualImportReviewer(provider_name)

    if provider == "greptile":
        config = ReviewerConfig(
            name="greptile",
            api_key_env="GREPTILE_API_KEY",
            model=os.environ.get("GREPTILE_MODEL"),
        )
        return GreptileReviewer(config)

    if provider == "coderabbit":
        config = ReviewerConfig(
            name="coderabbit",
            api_key_env="CODERABBIT_API_KEY",
            model=os.environ.get("CODERABBIT_MODEL"),
        )
        return CodeRabbitReviewer(config)

    if provider == "proofline":
        config = ReviewerConfig(
            name="proofline",
            api_key_env="PROOFLINE_API_KEY",
            model=os.environ.get("PROOFLINE_MODEL"),
        )
        return ProoflineReviewer(config)

    raise ValueError(f"Unknown provider: {provider}. Supported: mock, greptile, coderabbit, proofline, manual:<name>")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m benchmark.real_reviewers <provider> [--import <review_file>]")
        print("Providers: mock, greptile, coderabbit, proofline, manual:<name>")
        sys.exit(1)

    provider = sys.argv[1]

    if provider.startswith("manual:") and "--import" in sys.argv:
        idx = sys.argv.index("--import")
        review_file = sys.argv[idx + 1]

        reviewer = create_reviewer_from_env(provider)
        with open(review_file) as f:
            raw_review = f.read()

        result = reviewer.import_review(
            raw_review=raw_review,
            case_id="01",
            base_commit="abc123",
            head_commit="def456",
        )
        print(json.dumps({
            "raw_review": result.raw_review,
            "model": result.model,
            "plan": result.plan,
            "external_review_url": result.external_review_url,
            "metadata": result.metadata,
        }, indent=2))
    else:
        try:
            reviewer = create_reviewer_from_env(provider)
            print(f"Created reviewer: {reviewer.name}")
            print(f"Config valid: {reviewer.config.get_api_key() is not None}")
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)

"""Real AI code reviewer integrations.

This module provides integrations with actual AI code review services.
Each integration must be tested and documented before use.

IMPORTANT:
- Never commit API keys or credentials to source control.
- Use environment variables for all secrets.
- Mock reviewer is for testing only and must be labelled as simulated.
"""

import os
import json
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any
tempfile = __import__("tempfile")
from urllib.parse import urlparse

import requests

from benchmark.reviewer import (
    ReviewRequest,
    ReviewResult,
    Reviewer,
    QuotaExceededError,
)


class SafeRedirectSession(requests.Session):
    """Requests session that validates redirect destinations and removes
    sensitive credentials whenever the effective origin changes.
    """

    def __init__(
        self,
        initial_origin: str = None,
        allowed_redirect_origins: set[str] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        parsed_init = urlparse(initial_origin) if initial_origin else None
        self.initial_origin = (
            parsed_init.hostname.lower()
            if parsed_init and parsed_init.hostname
            else None
        )

        normalized_allowed = set()

        if allowed_redirect_origins:
            for origin in allowed_redirect_origins:
                if not isinstance(origin, str) or not origin.strip():
                    raise ValueError(
                        "Allowed redirect origins must be non-empty strings."
                    )

                origin = origin.strip()

                if "://" in origin:
                    parsed = urlparse(origin)

                    if parsed.scheme.lower() != "https":
                        raise ValueError(
                            "Allowed redirect origins must use HTTPS."
                        )

                    if parsed.username or parsed.password:
                        raise ValueError(
                            "Allowed redirect origins cannot contain credentials."
                        )

                    try:
                        port = parsed.port
                    except (ValueError, TypeError, OverflowError) as error:
                        raise ValueError(
                            f"Malformed allowed redirect origin port: {error}"
                        ) from error

                    if port is not None and port != 443:
                        raise ValueError(
                            "Allowed redirect origins must use port 443."
                        )

                    if parsed.hostname:
                        normalized_allowed.add(parsed.hostname.lower())
                else:
                    host = origin.lower()

                    if "/" in host or "@" in host or "?" in host or "#" in host:
                        raise ValueError(
                            f"Invalid allowed redirect hostname: {origin}"
                        )

                    normalized_allowed.add(host)

        self.allowed_redirect_origins = normalized_allowed
        self.max_redirects = 5

        if (
            self.initial_origin
            and self.initial_origin not in self.allowed_redirect_origins
        ):
            raise ValueError(
                f"Initial origin {self.initial_origin} "
                "is not in the allowed redirect origins."
            )

    @staticmethod
    def _get_effective_origin(parsed):
        """Return normalized (scheme, hostname, effective port)."""

        try:
            scheme = (parsed.scheme or "https").lower()
            hostname = (parsed.hostname or "").lower()
            port = parsed.port
        except (ValueError, TypeError, OverflowError) as error:
            raise requests.exceptions.HTTPError(
                f"Malformed redirect port or hostname: {error}"
            ) from error

        if port is None:
            port = 443 if scheme == "https" else 80

        return scheme, hostname, port

    def rebuild_auth(self, prepared_request, response):
        """Validate redirect destination and prevent credential leakage."""

        orig_url = (
        getattr(getattr(response, "request", None), "url", None)
        or getattr(response, "url", None)
        )
        new_url = prepared_request.url

        if not orig_url or not new_url:
            return super().rebuild_auth(prepared_request, response)

        try:
            original_parsed = urlparse(orig_url)
            destination_parsed = urlparse(new_url)
        except (ValueError, TypeError) as error:
            raise requests.exceptions.HTTPError(
                f"Malformed redirect URL: {error}"
            ) from error

        original_origin = self._get_effective_origin(original_parsed)
        destination_origin = self._get_effective_origin(destination_parsed)

        # Strip credentials before validation, including for rejected redirects.
        if original_origin != destination_origin:
            prepared_request.headers.pop("Authorization", None)
            prepared_request.headers.pop("X-GitHub-Token", None)

        if (
            destination_parsed.username is not None
            or destination_parsed.password is not None
        ):
            raise requests.exceptions.HTTPError(
                f"Redirect destination cannot contain embedded credentials."
            )

        scheme, hostname, port = destination_origin

        if scheme != "https":
            raise requests.exceptions.HTTPError(
               f"Redirect to non-HTTPS scheme rejected: {scheme}"
         )

        if port != 443:
            raise requests.exceptions.HTTPError(
                f"Redirect port must be 443, got {port}"
            )

        if not hostname:
            raise requests.exceptions.HTTPError(
                f"Redirect destination missing hostname."
            )

        if hostname not in self.allowed_redirect_origins:
            raise requests.exceptions.HTTPError(
                f"Redirect to untrusted origin: {hostname}. "
                f"Allowed origins: {self.allowed_redirect_origins}"
            )

        # Preserve Requests' normal authentication handling.
        super().rebuild_auth(prepared_request, response)

@dataclass
class ReviewerConfig:
    """Configuration for a real reviewer."""

    name: str
    api_key_env: str
    base_url: str | None = None
    model: str | None = None
    extra_headers: dict[str, str] = None

    def __post_init__(self):
        if self.extra_headers is None:
            self.extra_headers = {}

        reserved = {"authorization", "x-github-token"}

        for key in self.extra_headers.keys():
            if key.lower() in reserved:
                raise ValueError(
                    f"Reserved authentication header not allowed in extra_headers: {key}"
                )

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
    """Adapter for importing reviews from external sources manually."""

    def __init__(self, provider_name: str):
        config = ReviewerConfig(
            name=provider_name,
            api_key_env="MANUAL_IMPORT_API_KEY",
            model=None,
            extra_headers={},
        )

        super().__init__(config)

        self.provider_name = provider_name
        self._review_storage = {}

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
        """Cache a manually imported review for an exact revision pair and model."""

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
                "execution_method": "manual_import",
                "case_id": case_id,
                "base_commit": base_commit,
                "head_commit": head_commit,
                "model": model,
            },
        )

        key = (case_id, base_commit, head_commit, model)
        self._review_storage[key] = result

        fallback_key = (case_id, base_commit, head_commit, None)

        if fallback_key not in self._review_storage:
            self._review_storage[fallback_key] = result

        return result

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Return a review only when its case, revisions, and model match."""

        requested_model = self.config.model

        key = (
            request.case_id,
            request.base_commit,
            request.head_commit,
            requested_model,
        )

        if key in self._review_storage:
            return self._review_storage[key]

        fallback_key = (
            request.case_id,
            request.base_commit,
            request.head_commit,
            None,
        )

        if fallback_key in self._review_storage:
            cached = self._review_storage[fallback_key]

            if (
                cached.model
                and requested_model
                and cached.model != requested_model
            ):
                raise ValueError(
                    f"Model mismatch during replay: requested model "
                    f"'{requested_model}' does not match review recorded "
                    f"for model '{cached.model}'."
                )

            return cached

        for (case_id, base_commit, head_commit, model), result in (
            self._review_storage.items()
        ):
            if (
                case_id == request.case_id
                and base_commit == request.base_commit
                and head_commit == request.head_commit
            ):
                if (
                    requested_model
                    and result.model
                    and result.model != requested_model
                ):
                    raise ValueError(
                        f"Model mismatch during replay: requested model "
                        f"'{requested_model}' does not match review recorded "
                        f"for model '{result.model}'."
                    )

                return result

        raise NotImplementedError(
            f"No imported review matches case '{request.case_id}' "
            "and the requested base/head commits."
        )

    def _validate_config(self):
        """Manual imports do not require API credentials."""
        pass


class GreptileReviewer(BaseRealReviewer):
    """Integration with Greptile AI code review.

    Documentation: https://docs.greptile.com/
    Uses the Greptile Query API: POST https://api.greptile.com/v2/query
    Authenticates via Authorization: Bearer <GREPTILE_API_KEY>.

    Note on Base/Head Commits & Limitations:
    Greptile's Query API evaluates natural language queries against indexed
    repository branches. It does not execute raw local git diff extraction
    directly.
    """

    _ALLOWED_GREPTILE_ORIGINS = {"api.greptile.com"}

    @classmethod
    def add_trusted_origin(cls, origin: str):
        """Add a trusted origin to the allowed Greptile base URL origins."""

        if not origin or not isinstance(origin, str) or not origin.strip():
            raise ValueError("Origin must be a non-empty string.")

        raw_origin = origin.strip()

        if "?" in raw_origin or "#" in raw_origin:
            raise ValueError(
                "Origin cannot contain query strings or fragments."
            )

        try:
            parsed = urlparse(raw_origin)
        except Exception as error:
            raise ValueError(f"Malformed origin URL: {error}") from error

        if parsed.scheme.lower() != "https":
            raise ValueError(
                f"Origin must use https scheme, got: '{parsed.scheme}'"
            )

        if not parsed.netloc:
            raise ValueError("Origin missing hostname/netloc.")

        if parsed.username or parsed.password:
            raise ValueError(
                "Origin cannot contain embedded credentials."
            )

        try:
            port = parsed.port
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(
                f"Malformed origin port: {error}"
            ) from error

        if port is not None and port != 443:
            raise ValueError(
                f"Origin port must be 443 or default, got: {port}"
            )

        if parsed.query or parsed.fragment:
            raise ValueError(
                "Origin cannot contain query strings or fragments."
            )

        if parsed.path and parsed.path != "/":
            raise ValueError(
                f"Origin cannot contain subpaths, got path: '{parsed.path}'"
            )

        try:
            hostname = parsed.hostname
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Malformed origin hostname: {error}"
            ) from error

        if not hostname:
            raise ValueError("Origin missing hostname.")

        cls._ALLOWED_GREPTILE_ORIGINS.add(hostname.lower())

    def _validate_base_url(self, base_url: str | None) -> str:
        """Validate Greptile base URL against strict trust boundaries and allowlist."""

        if base_url is None:
            return "https://api.greptile.com/v2"

        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(
                "Greptile base_url cannot be empty or blank."
            )

        raw_url = base_url.strip()

        if "?" in raw_url or "#" in raw_url:
            raise ValueError(
                "Greptile base_url cannot contain query strings or fragments."
            )

        try:
            parsed = urlparse(raw_url)
        except Exception as error:
            raise ValueError(
                f"Malformed Greptile base_url: {error}"
            ) from error

        if parsed.scheme.lower() != "https":
            raise ValueError(
                f"Greptile base_url must use https scheme, got: '{parsed.scheme}'"
            )

        if not parsed.netloc:
            raise ValueError(
                "Greptile base_url missing hostname/netloc."
            )

        if "@" in parsed.netloc or parsed.username or parsed.password:
            raise ValueError(
                "Greptile base_url cannot contain embedded username "
                "or password credentials."
            )

        try:
            port = parsed.port
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(
                f"Malformed Greptile base_url port: {error}"
            ) from error

        if port is not None and port != 443:
            raise ValueError(
                f"Greptile base_url port must be 443 or default, got: {port}"
            )

        if parsed.query or parsed.fragment:
            raise ValueError(
                "Greptile base_url cannot contain query strings or fragments."
            )

        if parsed.path not in ("/v2", "/v2/"):
            raise ValueError(
                f"Greptile base_url path must be '/v2' or '/v2/', "
                f"got: '{parsed.path}'"
            )

        try:
            hostname = parsed.hostname
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Malformed Greptile base_url hostname: {error}"
            ) from error

        if not hostname:
            raise ValueError(
                "Greptile base_url missing hostname."
            )

        hostname_lower = hostname.lower()

        if hostname_lower not in self._ALLOWED_GREPTILE_ORIGINS:
            raise ValueError(
                f"Greptile base_url hostname '{hostname_lower}' "
                "is not in the trusted allowlist."
            )

        return raw_url.rstrip("/")

    def _validate_config(self):
        # Validate base URL first before touching API keys or tokens.
        self._validate_base_url(self.config.base_url)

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
                "Explicitly configure GREPTILE_REPOSITORY "
                "(e.g. 'my-org/my-repo')."
            )

        branch = os.environ.get("GREPTILE_BRANCH")

        if not branch or not isinstance(branch, str) or not branch.strip():
            raise ValueError(
                "GREPTILE_BRANCH environment variable not set or blank. "
                "Explicitly configure GREPTILE_BRANCH (e.g. 'main')."
            )

        github_token = (
            os.environ.get("GREPTILE_GITHUB_TOKEN")
            or os.environ.get("GITHUB_TOKEN")
        )

        if (
            not github_token
            or not isinstance(github_token, str)
            or not github_token.strip()
        ):
            raise ValueError(
                "GitHub token environment variable "
                "(GITHUB_TOKEN or GREPTILE_GITHUB_TOKEN) not set or blank. "
                "Greptile API requires X-GitHub-Token for repository access."
            )

        if "\r" in github_token or "\n" in github_token:
            raise ValueError(
                "GitHub token contains invalid HTTP header characters."
            )

    def _sanitize_error(self, err_str: str, headers: dict) -> str:
        """Redact API keys, Bearer tokens, and GitHub tokens."""

        if not err_str:
            return ""

        sanitized = err_str
        api_key = self.config.get_api_key()

        if api_key:
            sanitized = sanitized.replace(api_key, "[REDACTED]")

        auth_header = headers.get("Authorization")

        if auth_header:
            sanitized = sanitized.replace(
                auth_header,
                "[REDACTED]",
            )

            if auth_header.startswith("Bearer "):
                token_part = auth_header[7:]

                if token_part:
                    sanitized = sanitized.replace(
                        token_part,
                        "[REDACTED]",
                    )

        gh_token = headers.get("X-GitHub-Token")

        if gh_token:
            sanitized = sanitized.replace(
                gh_token,
                "[REDACTED]",
            )

        return sanitized

    def _build_request_payload(
        self,
        request: ReviewRequest,
    ) -> tuple[str, dict, dict]:
        """Construct the endpoint URL, headers, and payload."""

        api_key = self.config.get_api_key()
        base_url = self._validate_base_url(self.config.base_url)
        endpoint = f"{base_url}/query"

        repo_identifier = os.environ.get("GREPTILE_REPOSITORY")
        branch_name = os.environ.get("GREPTILE_BRANCH", "").strip()

        if not branch_name:
            raise ValueError(
                "GREPTILE_BRANCH environment variable is required."
            )

        github_token = (
            os.environ.get("GREPTILE_GITHUB_TOKEN")
            or os.environ.get("GITHUB_TOKEN")
        )

        if not github_token or not github_token.strip():
            raise ValueError(
                "GitHub token (GITHUB_TOKEN or GREPTILE_GITHUB_TOKEN) "
                "is required."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-GitHub-Token": github_token.strip(),
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }

        query_text = (
            f"Review the code changes between commit "
            f"{request.base_commit} and {request.head_commit}. "
            "Identify bugs, security vulnerabilities, edge-case flaws, "
            f"and correctness issues. Context mode: "
            f"{request.context_condition}."
        )

        if request.evidence_content:
            query_text += f"\n\nAdditional Case Evidence:\n{request.evidence_content}"

        base_commit = (request.base_commit or "unknown")[:7]
        head_commit = (request.head_commit or "unknown")[:7]
        uuid_part = (request.attempt_uuid or "").strip()
        if not uuid_part and request.attempt_id is not None:
            uuid_part = f"att-{request.attempt_id}"
        if not uuid_part:
            raise ValueError("attempt_uuid is required for generating API request session ID.")

        parts = [
            "benchmark",
            request.case_id,
            request.context_condition,
            base_commit,
            head_commit,
            uuid_part,
        ]

        session_id = "-".join(parts)
        query_id = session_id.replace("benchmark-", "query-", 1)

        payload = {
            "messages": [
                {
                    "id": query_id,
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
            "sessionId": session_id,
            "stream": False,
        }

        if self.config.model:
            payload["model"] = self.config.model

        return endpoint, headers, payload

    def _parse_response(
        self,
        data: Any,
        request: ReviewRequest,
        latency_seconds: float,
    ) -> ReviewResult:
        """Parse and validate the Greptile API response."""

        if not isinstance(data, dict):
            raise RuntimeError(
                "Greptile API returned non-dictionary JSON response "
                f"(type: {type(data).__name__})"
            )

        message = data.get("message")

        if (
            not message
            or not isinstance(message, str)
            or not message.strip()
        ):
            raise RuntimeError(
                "Greptile API response missing, empty, "
                "or invalid 'message' field."
            )

        sources = data.get("sources", [])
        validated_sources = []

        if sources is not None:
            if not isinstance(sources, list):
                raise RuntimeError(
                    "Greptile API response 'sources' field must be a list."
                )

            for source in sources:
                if isinstance(source, dict):
                    validated_sources.append(source)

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
            raise RuntimeError(
                "Greptile API response 'model' must be a string."
            )

        if plan is not None and not isinstance(plan, str):
            raise RuntimeError(
                "Greptile API response 'plan' must be a string."
            )

        if review_url is not None and not isinstance(review_url, str):
            raise RuntimeError(
                "Greptile API response review URL must be a string."
            )

        return ReviewResult(
            raw_review=message.strip(),
            model=model,
            plan=plan,
            external_review_url=review_url,
            metadata=metadata,
        )

    def review(self, request: ReviewRequest) -> ReviewResult:
        """Submit a review with bounded retries and safe error handling."""

        max_attempts = 3
        backoff_factor = 1.0

        failed_error_msg = None
        failed_attempt = 0
        malformed_json_msg = None
        quota_exceeded = False

        for attempt in range(1, max_attempts + 1):
            start_time = time.time()

            try:
                endpoint, headers, payload = self._build_request_payload(
                    request
                )

                with SafeRedirectSession(
                    initial_origin=endpoint,
                    allowed_redirect_origins=self._ALLOWED_GREPTILE_ORIGINS,
                ) as session:
                    response = session.post(
                        endpoint,
                        headers=headers,
                        json=payload,
                        timeout=120,
                        allow_redirects=True,
                    )

                latency_seconds = time.time() - start_time

                if response.status_code == 429:
                    quota_exceeded = True
                    break

                if response.status_code != 200:
                    http_error = requests.exceptions.HTTPError(
                        f"Unexpected HTTP response status "
                        f"{response.status_code}: {response.text[:200]}"
                    )
                    http_error.response = response
                    raise http_error

                response.raise_for_status()

                try:
                    data = response.json()
                except ValueError as json_error:
                    malformed_json_msg = self._sanitize_error(
                        str(json_error),
                        headers,
                    )
                    break

                return self._parse_response(
                    data,
                    request,
                    latency_seconds,
                )

            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.HTTPError,
                requests.exceptions.RequestException,
                RuntimeError,
            ) as error:
                status_code = getattr(
                    getattr(error, "response", None),
                    "status_code",
                    None,
                )

                if status_code == 429:
                    quota_exceeded = True
                    break

                is_transient = (
                    status_code in {500, 502, 503, 504}
                    or isinstance(
                        error,
                        (
                            requests.exceptions.Timeout,
                            requests.exceptions.ConnectionError,
                        ),
                    )
                )

                failed_attempt = attempt
                failed_error_msg = self._sanitize_error(
                    str(error),
                    locals().get("headers", {}),
                )

                if is_transient and attempt < max_attempts:
                    time.sleep(
                        backoff_factor * (2 ** (attempt - 1))
                    )
                    continue

                break

        if quota_exceeded:
            raise QuotaExceededError(
                "Greptile API quota/rate limit exceeded (HTTP 429)."
            )

        if malformed_json_msg:
            raise RuntimeError(
                "Greptile API returned malformed JSON response: "
                f"{malformed_json_msg}"
            )

        if failed_error_msg:
            if failed_attempt >= max_attempts:
                raise RuntimeError(
                    f"Greptile API request failed after "
                    f"{max_attempts} attempts: {failed_error_msg}"
                )

            raise RuntimeError(
                f"Greptile API error after {failed_attempt} attempt(s): "
                f"{failed_error_msg}"
            )

        raise RuntimeError(
            "Greptile API request failed unexpectedly."
        )


class CodeRabbitReviewer(BaseRealReviewer):
    """Integration adapter for CodeRabbit AI code review."""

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
            "To grade or record CodeRabbit reviews, import them using "
            "the ManualImportReviewer (provider 'manual:coderabbit')."
        )


class ProoflineReviewer(BaseRealReviewer):
    """Integration adapter for Proofline hosted code review."""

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
            "Proofline does not offer a public standalone review REST API "
            "in this environment. To grade or benchmark Proofline reviews, "
            "obtain them from the dashboard and import them using "
            "the ManualImportReviewer (provider 'manual:proofline')."
        )


def create_reviewer_from_env(provider: str) -> Reviewer:
    """Create a reviewer from environment configuration.

    Supported providers:
    - mock
    - greptile
    - coderabbit
    - proofline
    - manual:<name>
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

    raise ValueError(
        f"Unknown provider: {provider}. Supported: "
        "mock, greptile, coderabbit, proofline, manual:<name>"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python -m benchmark.real_reviewers "
            "<provider> [--import <review_file>]"
        )
        print(
            "Providers: mock, greptile, coderabbit, "
            "proofline, manual:<name>"
        )
        sys.exit(1)

    provider = sys.argv[1]

    if provider.startswith("manual:") and "--import" in sys.argv:
        idx = sys.argv.index("--import")

        if idx + 1 >= len(sys.argv):
            print("Error: --import requires a review file path.")
            sys.exit(1)

        review_file = sys.argv[idx + 1]

        reviewer = create_reviewer_from_env(provider)

        with open(review_file, encoding="utf-8") as file:
            raw_review = file.read()

        result = reviewer.import_review(
            raw_review=raw_review,
            case_id="01",
            base_commit="abc123",
            head_commit="def456",
        )

        print(
            json.dumps(
                {
                    "raw_review": result.raw_review,
                    "model": result.model,
                    "plan": result.plan,
                    "external_review_url": result.external_review_url,
                    "metadata": result.metadata,
                },
                indent=2,
            )
        )

    else:
        try:
            reviewer = create_reviewer_from_env(provider)

            print(f"Created reviewer: {reviewer.name}")

            config_valid = (
                reviewer.config.get_api_key() is not None
                if hasattr(reviewer, "config")
                else True
            )

            print(f"Config valid: {config_valid}")

        except ValueError as error:
            print(f"Error: {error}")
            sys.exit(1)

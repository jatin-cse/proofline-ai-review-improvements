"""Tests for real reviewer integrations."""

import json
import os
import pytest

from benchmark.real_reviewers import (
    ReviewerConfig,
    ManualImportReviewer,
    GreptileReviewer,
    CodeRabbitReviewer,
    ProoflineReviewer,
    BaseRealReviewer,
    create_reviewer_from_env,
)
from benchmark.reviewer import ReviewRequest


@pytest.fixture(autouse=True)
def default_greptile_env(monkeypatch):
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "mock-gh-token")


@pytest.fixture
def review_request():
    return ReviewRequest(
        case_id="01",
        repository_path=".",
        base_commit="abc123",
        head_commit="def456",
        attempt_uuid="12345678-1234-5678-1234-567812345678",
    )


def test_reviewer_config_get_api_key(monkeypatch):
    config = ReviewerConfig(name="test", api_key_env="TEST_API_KEY")

    monkeypatch.setenv("TEST_API_KEY", "secret-key-123")
    assert config.get_api_key() == "secret-key-123"

    monkeypatch.delenv("TEST_API_KEY", raising=False)
    assert config.get_api_key() is None


def test_manual_import_reviewer(review_request):
    reviewer = ManualImportReviewer("greptile")

    result = reviewer.import_review(
        raw_review="This is a manual review.",
        case_id="01",
        base_commit="abc123",
        head_commit="def456",
        model="claude-3",
        plan="free",
        external_review_url="https://example.com/review/123",
    )

    assert result.raw_review == "This is a manual review."
    assert result.model == "claude-3"
    assert result.plan == "free"
    assert result.external_review_url == "https://example.com/review/123"
    assert result.metadata["imported"] is True
    assert result.metadata["provider"] == "greptile"
    assert result.metadata["import_method"] == "manual"

    # Verify review() returns the cached review for this case
    cached_review = reviewer.review(review_request)
    assert cached_review == result


def test_manual_import_reviewer_no_auto_execution(review_request):
    reviewer = ManualImportReviewer("test")

    with pytest.raises(NotImplementedError):
        reviewer.review(review_request)


def test_greptile_reviewer_requires_api_key(monkeypatch):
    monkeypatch.delenv("GREPTILE_API_KEY", raising=False)

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")

    with pytest.raises(ValueError, match="GREPTILE_API_KEY"):
        GreptileReviewer(config)


def test_coderabbit_reviewer_requires_api_key(monkeypatch):
    monkeypatch.delenv("CODERABBIT_API_KEY", raising=False)

    config = ReviewerConfig(name="coderabbit", api_key_env="CODERABBIT_API_KEY")

    with pytest.raises(ValueError, match="CODERABBIT_API_KEY"):
        CodeRabbitReviewer(config)


def test_proofline_reviewer_requires_api_key(monkeypatch):
    monkeypatch.delenv("PROOFLINE_API_KEY", raising=False)

    config = ReviewerConfig(name="proofline", api_key_env="PROOFLINE_API_KEY")

    with pytest.raises(ValueError, match="PROOFLINE_API_KEY"):
        ProoflineReviewer(config)


def test_create_reviewer_from_env_mock():
    reviewer = create_reviewer_from_env("mock")
    assert reviewer.name == "mock"


def test_create_reviewer_from_env_manual():
    reviewer = create_reviewer_from_env("manual:greptile")
    assert isinstance(reviewer, ManualImportReviewer)
    assert reviewer.provider_name == "greptile"


def test_create_reviewer_from_env_unknown():
    with pytest.raises(ValueError, match="Unknown provider"):
        create_reviewer_from_env("nonexistent-provider")


def test_create_reviewer_from_env_greptile_without_key(monkeypatch):
    monkeypatch.delenv("GREPTILE_API_KEY", raising=False)

    with pytest.raises(ValueError):
        create_reviewer_from_env("greptile")


def test_create_reviewer_from_env_greptile_with_key(monkeypatch):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "test-org/test-repo")

    reviewer = create_reviewer_from_env("greptile")
    assert isinstance(reviewer, GreptileReviewer)


def test_secrets_not_in_source():
    """Verify no secrets are hardcoded in source files."""
    import inspect
    from benchmark import real_reviewers

    source = inspect.getsource(real_reviewers)

    # Should not contain actual API keys (just environment variable names)
    assert "sk-" not in source
    assert "ghp_" not in source
    assert "Bearer " in source  # Should use env vars, not hardcoded tokens


def test_greptile_request_construction(monkeypatch, review_request):
    """Test Greptile query payload construction."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-abc")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "test-org/test-repo")
    monkeypatch.setenv("GITHUB_TOKEN", "mock-gh-token")

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    endpoint, headers, payload = reviewer._build_request_payload(review_request)

    assert endpoint == "https://api.greptile.com/v2/query"
    assert headers["Authorization"] == "Bearer test-key-abc"
    assert headers["X-GitHub-Token"] == "mock-gh-token"
    assert headers["Content-Type"] == "application/json"
    base_c = review_request.base_commit[:7]
    head_c = review_request.head_commit[:7]
    assert payload["sessionId"] == f"benchmark-{review_request.case_id}-{review_request.context_condition}-{base_c}-{head_c}-{review_request.attempt_uuid}"
    assert payload["stream"] is False
    assert len(payload["repositories"]) == 1
    assert payload["repositories"][0]["repository"] == "test-org/test-repo"
    assert "abc123" in payload["messages"][0]["content"]
    assert "def456" in payload["messages"][0]["content"]


def test_greptile_response_parsing(monkeypatch, review_request):
    """Test Greptile response parsing into ReviewResult."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-abc")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "test-org/test-repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", model="gpt-4o")
    reviewer = GreptileReviewer(config)

    mock_api_data = {
        "message": "Potential bug identified at line 42: unchecked None dereference.",
        "sources": [{"filepath": "src/main.py", "lineno": 42}],
        "review_url": "https://greptile.com/review/123",
        "plan": "team",
    }

    result = reviewer._parse_response(mock_api_data, review_request, latency_seconds=1.5)

    assert result.raw_review == "Potential bug identified at line 42: unchecked None dereference."
    assert result.model == "gpt-4o"
    assert result.plan == "team"
    assert result.external_review_url == "https://greptile.com/review/123"
    assert result.metadata["provider"] == "greptile"
    assert result.metadata["sources_count"] == 1
    assert result.metadata["latency_seconds"] == 1.5


def test_greptile_review_mocked_http(monkeypatch, review_request):
    """Test Greptile review() execution with mocked requests HTTP call."""
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-abc")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "test-org/test-repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "message": "Mock Greptile review finding.",
        "sources": [],
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.Session.post", return_value=mock_resp) as mock_post:
        result = reviewer.review(review_request)
        assert mock_post.call_args.kwargs["allow_redirects"] is True
        assert mock_post.called
        assert result.raw_review == "Mock Greptile review finding."


def test_coderabbit_review_raises_not_implemented(monkeypatch, review_request):
    """Verify CodeRabbit clearly raises NotImplementedError directing to manual import."""
    monkeypatch.setenv("CODERABBIT_API_KEY", "test-cr-key")
    config = ReviewerConfig(name="coderabbit", api_key_env="CODERABBIT_API_KEY")
    reviewer = CodeRabbitReviewer(config)

    with pytest.raises(NotImplementedError, match="ManualImportReviewer"):
        reviewer.review(review_request)


def test_proofline_review_raises_not_implemented(monkeypatch, review_request):
    """Verify Proofline clearly raises NotImplementedError directing to manual import."""
    monkeypatch.setenv("PROOFLINE_API_KEY", "test-pl-key")
    config = ReviewerConfig(name="proofline", api_key_env="PROOFLINE_API_KEY")
    reviewer = ProoflineReviewer(config)

    with pytest.raises(NotImplementedError, match="ManualImportReviewer"):
        reviewer.review(review_request)


def test_greptile_requires_explicit_repository(monkeypatch):
    """Verify Greptile rejects missing or fallback repository configuration."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")

    # Missing repository
    monkeypatch.delenv("GREPTILE_REPOSITORY", raising=False)
    with pytest.raises(ValueError, match="GREPTILE_REPOSITORY"):
        GreptileReviewer(config)

    # Placeholder repository "owner/repo"
    monkeypatch.setenv("GREPTILE_REPOSITORY", "owner/repo")
    with pytest.raises(ValueError, match="GREPTILE_REPOSITORY"):
        GreptileReviewer(config)


def test_greptile_requires_explicit_branch(monkeypatch):
    """Verify Greptile rejects missing or blank branch configuration."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")

    # Missing branch
    monkeypatch.delenv("GREPTILE_BRANCH", raising=False)
    with pytest.raises(ValueError, match="GREPTILE_BRANCH"):
        GreptileReviewer(config)

    # Blank branch
    monkeypatch.setenv("GREPTILE_BRANCH", "   ")
    with pytest.raises(ValueError, match="GREPTILE_BRANCH"):
        GreptileReviewer(config)


def test_greptile_quota_limit_429(monkeypatch, review_request):
    """Test Greptile quota limit (HTTP 429) raises QuotaExceededError and does not retry."""
    from unittest.mock import MagicMock, patch
    from benchmark.reviewer import QuotaExceededError

    monkeypatch.setenv("GREPTILE_API_KEY", "secret-bearer-token-xyz")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.text = "Rate limit reached for secret-bearer-token-xyz"

    with patch("requests.Session.post", return_value=mock_resp) as mock_post:
        with pytest.raises(QuotaExceededError):
            reviewer.review(review_request)
        # Should not retry 429
        assert mock_post.call_count == 1


def test_greptile_transient_retry_success(monkeypatch, review_request):
    """Test Greptile retries on server error (HTTP 500) and succeeds on subsequent attempt."""
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    fail_resp = MagicMock()
    fail_resp.status_code = 500
    fail_resp.raise_for_status.side_effect = Exception("Internal Server Error")

    success_resp = MagicMock()
    success_resp.status_code = 200
    success_resp.json.return_value = {"message": "Success after retry"}
    success_resp.raise_for_status = MagicMock()

    with patch("requests.Session.post", side_effect=[fail_resp, success_resp]) as mock_post, \
         patch("time.sleep") as mock_sleep:
        result = reviewer.review(review_request)
        assert mock_post.call_count == 2
        assert mock_sleep.called
        assert result.raw_review == "Success after retry"


def test_greptile_malformed_json_response(monkeypatch, review_request):
    """Test Greptile handles malformed JSON responses safely."""
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.side_effect = ValueError("Invalid JSON")

    with patch("requests.Session.post", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="malformed JSON"):
            reviewer.review(review_request)


def test_greptile_secret_sanitization_in_errors(monkeypatch, review_request):
    """Test API keys and tokens are never exposed in error messages."""
    from unittest.mock import patch
    import requests

    secret_key = "super-secret-greptile-api-key-123"
    github_token = "ghp_secretgithubtoken999"

    monkeypatch.setenv("GREPTILE_API_KEY", secret_key)
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_TOKEN", github_token)

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    # Simulate connection error whose exception string might echo headers/request
    req_exc = requests.exceptions.ConnectionError(f"Failed to connect using Bearer {secret_key} and token {github_token}")

    with patch("requests.Session.post", side_effect=req_exc):
        with pytest.raises(RuntimeError) as exc_info:
            reviewer.review(review_request)

        err_str = str(exc_info.value)
        assert secret_key not in err_str
        assert github_token not in err_str
        assert "[REDACTED]" in err_str


def test_greptile_response_validation_non_dict(monkeypatch, review_request):
    """Test Greptile response validation rejects non-dictionary JSON responses."""
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = ["not", "a", "dictionary"]

    with patch("requests.Session.post", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="non-dictionary JSON"):
            reviewer.review(review_request)


def test_greptile_response_validation_empty_message(monkeypatch, review_request):
    """Test Greptile response validation rejects missing or empty message fields."""
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"message": "   "}

    with patch("requests.Session.post", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="missing, empty, or invalid 'message'"):
            reviewer.review(review_request)


def test_greptile_branch_configuration(monkeypatch, review_request):
    """Test Greptile branch configuration is correctly included in request payload."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "release-v2")

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    _, _, payload = reviewer._build_request_payload(review_request)
    assert payload["repositories"][0]["branch"] == "release-v2"


def test_greptile_commit_diff_verified_metadata(monkeypatch, review_request):
    """Test Greptile result metadata indicates commit diff is unverified (natural-language query)."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    data = {"message": "All good.", "sources": []}
    result = reviewer._parse_response(data, review_request, latency_seconds=0.5)

    assert result.metadata["commit_diff_verified"] is False


def test_greptile_requires_explicit_github_token(monkeypatch):
    """Verify Greptile rejects missing or blank GitHub token configuration."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")

    # Missing GitHub token
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GREPTILE_GITHUB_TOKEN", raising=False)
    with pytest.raises(ValueError, match="GitHub token"):
        GreptileReviewer(config)

    # Blank GitHub token
    monkeypatch.setenv("GITHUB_TOKEN", "   ")
    with pytest.raises(ValueError, match="GitHub token"):
        GreptileReviewer(config)


def test_greptile_supports_both_github_token_env_vars(monkeypatch, review_request):
    """Verify both GITHUB_TOKEN and GREPTILE_GITHUB_TOKEN are supported for X-GitHub-Token."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")

    # Test GITHUB_TOKEN
    monkeypatch.delenv("GREPTILE_GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "gh-token-alpha")
    reviewer1 = GreptileReviewer(config)
    _, headers1, _ = reviewer1._build_request_payload(review_request)
    assert headers1["X-GitHub-Token"] == "gh-token-alpha"

    # Test GREPTILE_GITHUB_TOKEN
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GREPTILE_GITHUB_TOKEN", "gh-token-beta")
    reviewer2 = GreptileReviewer(config)
    _, headers2, _ = reviewer2._build_request_payload(review_request)
    assert headers2["X-GitHub-Token"] == "gh-token-beta"


def test_greptile_github_token_rejects_crlf(monkeypatch, review_request):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "token-with-\r\ninjection")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    with pytest.raises(ValueError, match="invalid HTTP header characters"):
        GreptileReviewer(config)


def test_greptile_fallback_github_token_rejects_crlf(monkeypatch, review_request):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GREPTILE_GITHUB_TOKEN", "token-with-\njection")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    with pytest.raises(ValueError, match="invalid HTTP header characters"):
        GreptileReviewer(config)


def test_greptile_invalid_header_exception_handled(monkeypatch, review_request):
    import requests
    from unittest.mock import patch

    synth_token = "synthetic-secret-123"
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", synth_token)
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    with patch("requests.Session.post", side_effect=requests.exceptions.InvalidHeader(f"Invalid header X-GitHub-Token: {synth_token}")):
        with pytest.raises(RuntimeError) as exc_info:
            reviewer.review(review_request)

        err_msg = str(exc_info.value)
        assert synth_token not in err_msg
        assert "Greptile API error" in err_msg


def test_greptile_exception_context_and_credentials_isolation(monkeypatch, review_request):
    """Verify Greptile API errors do not leak credentials and have None context/cause."""
    from unittest.mock import MagicMock, patch
    import requests
    from benchmark.reviewer import QuotaExceededError

    secret_key = "sk-secret-api-key-12345"
    github_token = "ghp_secretgithubtoken67890"

    monkeypatch.setenv("GREPTILE_API_KEY", secret_key)
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_TOKEN", github_token)

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    # 1. Test HTTP error containing credentials in message/response
    mock_resp = MagicMock()
    mock_resp.status_code = 500
    http_err = requests.exceptions.HTTPError(
        f"500 Server Error for URL: https://api.greptile.com/v2/query?key={secret_key}"
    )
    http_err.response = mock_resp

    with patch("requests.Session.post", side_effect=http_err) as mock_post:
        with pytest.raises(RuntimeError) as exc_info:
            reviewer.review(review_request)

        err_str = str(exc_info.value)
        assert secret_key not in err_str
        assert github_token not in err_str
        assert "[REDACTED]" in err_str
        assert exc_info.value.__context__ is None
        assert exc_info.value.__cause__ is None
        assert mock_post.call_count == 3

    # 2. Test HTTP 429 quota error context
    mock_resp_429 = MagicMock()
    mock_resp_429.status_code = 429
    with patch("requests.Session.post", return_value=mock_resp_429):
        with pytest.raises(QuotaExceededError) as exc_info_429:
            reviewer.review(review_request)
        assert exc_info_429.value.__context__ is None
        assert exc_info_429.value.__cause__ is None

    # 3. Test malformed JSON response context
    mock_resp_json = MagicMock()
    mock_resp_json.status_code = 200
    mock_resp_json.json.side_effect = ValueError(f"Expecting value with token {secret_key}")
    with patch("requests.Session.post", return_value=mock_resp_json):
        with pytest.raises(RuntimeError) as exc_info_json:
            reviewer.review(review_request)
        json_err_str = str(exc_info_json.value)
        assert secret_key not in json_err_str
        assert exc_info_json.value.__context__ is None
        assert exc_info_json.value.__cause__ is None


def test_greptile_payload_uniqueness_and_stability(monkeypatch):
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    # 1. Two distinct attempts with identical case/context/commits but different attempt_uuid must not collide
    req_att1 = ReviewRequest(case_id="01", repository_path=".", base_commit="abc1111", head_commit="def2222", context_condition="code_only", attempt_id=1, attempt_uuid="uuid-1111-1111")
    req_att2 = ReviewRequest(case_id="01", repository_path=".", base_commit="abc1111", head_commit="def2222", context_condition="code_only", attempt_id=2, attempt_uuid="uuid-2222-2222")

    _, _, p_att1 = reviewer._build_request_payload(req_att1)
    _, _, p_att2 = reviewer._build_request_payload(req_att2)

    assert p_att1["sessionId"] != p_att2["sessionId"]
    assert p_att1["messages"][0]["id"] != p_att2["messages"][0]["id"]

    # 2. Retries of the same attempt (same attempt_uuid) must produce stable (identical) IDs
    req_retry1 = ReviewRequest(case_id="01", repository_path=".", base_commit="abc1111", head_commit="def2222", context_condition="code_only", attempt_id=1, attempt_uuid="uuid-1111-1111")
    req_retry2 = ReviewRequest(case_id="01", repository_path=".", base_commit="abc1111", head_commit="def2222", context_condition="code_only", attempt_id=1, attempt_uuid="uuid-1111-1111")

    _, _, p_r1 = reviewer._build_request_payload(req_retry1)
    _, _, p_r2 = reviewer._build_request_payload(req_retry2)

    assert p_r1["sessionId"] == p_r2["sessionId"]
    assert p_r1["messages"][0]["id"] == p_r2["messages"][0]["id"]

    # 3. Different commits/context must also have unique IDs
    req3 = ReviewRequest(case_id="01", repository_path=".", base_commit="abc3333", head_commit="def4444", context_condition="full", attempt_id=1, attempt_uuid="uuid-1111-1111")
    _, _, p3 = reviewer._build_request_payload(req3)

    assert p_att1["sessionId"] != p3["sessionId"]
    assert p_att1["messages"][0]["id"] != p3["messages"][0]["id"]


def test_manual_import_model_replay_verification():
    reviewer = ManualImportReviewer("greptile")
    reviewer.import_review(
        raw_review="Review for model A",
        case_id="01",
        base_commit="abc",
        head_commit="def",
        model="claude-opus-5-5",
    )
    reviewer.import_review(
        raw_review="Review for model B",
        case_id="01",
        base_commit="abc",
        head_commit="def",
        model="claude-sonnet-5-5",
    )

    reviewer.config.model = "claude-opus-5-5"
    res1 = reviewer.review(ReviewRequest(case_id="01", repository_path=".", base_commit="abc", head_commit="def"))
    assert res1.raw_review == "Review for model A"

    reviewer.config.model = "claude-sonnet-5-5"
    res2 = reviewer.review(ReviewRequest(case_id="01", repository_path=".", base_commit="abc", head_commit="def"))
    assert res2.raw_review == "Review for model B"

    reviewer.config.model = "gpt-4"
    with pytest.raises(ValueError, match="Model mismatch during replay"):
        reviewer.review(ReviewRequest(case_id="01", repository_path=".", base_commit="abc", head_commit="def"))


def test_real_reviewers_cli_mock(monkeypatch, capsys):
    import sys
    import runpy

    monkeypatch.setattr(sys, "argv", ["real_reviewers.py", "mock"])
    try:
        runpy.run_module("benchmark.real_reviewers", run_name="__main__")
    except SystemExit as e:
        assert e.code is None or e.code == 0

    output = capsys.readouterr().out
    assert "Created reviewer: mock" in output
    assert "Config valid: True" in output


def test_real_reviewers_cli_greptile(monkeypatch, capsys):
    import sys
    import runpy

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-123")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "gh-token")
    monkeypatch.setattr(sys, "argv", ["real_reviewers.py", "greptile"])
    try:
        runpy.run_module("benchmark.real_reviewers", run_name="__main__")
    except SystemExit as e:
        assert e.code is None or e.code == 0

    output = capsys.readouterr().out
    assert "Created reviewer: greptile" in output
    assert "Config valid: True" in output


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com:invalid/path",
        "https://api.example.com:99999/path",
    ],
)
def test_malformed_redirect_ports_rejection(url):
    from urllib.parse import urlparse
    from benchmark.real_reviewers import SafeRedirectSession
    import requests

    with pytest.raises(
        requests.exceptions.HTTPError,
        match="Malformed redirect port",
    ):
        SafeRedirectSession._get_effective_origin(urlparse(url))
def test_terminal_http_302_307_explicit_rejection(monkeypatch, review_request):
    from benchmark.real_reviewers import GreptileReviewer, ReviewerConfig
    import requests
    from unittest.mock import MagicMock, patch

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 302
    mock_resp.text = '{"message": "Redirected message body"}'
    mock_resp.json.return_value = {"message": "Redirected message body"}

    with patch("requests.Session.post", return_value=mock_resp):
        with pytest.raises((requests.exceptions.HTTPError, RuntimeError), match="Unexpected HTTP response status 302"):
            reviewer.review(review_request)

    mock_resp_307 = MagicMock()
    mock_resp_307.status_code = 307
    mock_resp_307.text = '{"message": "Temporary redirect message"}'
    mock_resp_307.json.return_value = {"message": "Temporary redirect message"}

    with patch("requests.Session.post", return_value=mock_resp_307):
        with pytest.raises((requests.exceptions.HTTPError, RuntimeError), match="Unexpected HTTP response status 307"):
            reviewer.review(review_request)



def test_safe_redirect_session_cross_origin_strips_credentials():
    from benchmark.real_reviewers import SafeRedirectSession
    import requests

    session = SafeRedirectSession(allowed_redirect_origins={"api.greptile.com"})

    class MockRequest:
        def __init__(self, url):
            self.url = url

    class MockResponse:
        def __init__(self, url):
            self.url = url
            self.request = MockRequest(url)

    class MockPreparedRequest:
        def __init__(self, url, headers):
            self.url = url
            self.headers = headers

    resp = MockResponse("https://api.greptile.com/v2/query")
    prep = MockPreparedRequest("https://evil.com/leak", {
        "Authorization": "Bearer secret-api-key",
        "X-GitHub-Token": "secret-gh-token"
    })

    with pytest.raises(requests.exceptions.HTTPError):
        session.rebuild_auth(prep, resp)

    assert "Authorization" not in prep.headers
    assert "X-GitHub-Token" not in prep.headers


def test_safe_redirect_session_same_origin_preserves_credentials():
    from benchmark.real_reviewers import SafeRedirectSession

    session = SafeRedirectSession(allowed_redirect_origins={"api.greptile.com"})

    class MockRequest:
        def __init__(self, url):
            self.url = url

    class MockResponse:
        def __init__(self, url):
            self.url = url
            self.request = MockRequest(url)

    class MockPreparedRequest:
        def __init__(self, url, headers):
            self.url = url
            self.headers = headers

    resp = MockResponse("https://api.greptile.com/v2/query")
    prep = MockPreparedRequest("https://api.greptile.com/v3/query", {
        "Authorization": "Bearer secret-api-key",
        "X-GitHub-Token": "secret-gh-token"
    })

    session.rebuild_auth(prep, resp)

    assert prep.headers["Authorization"] == "Bearer secret-api-key"
    assert prep.headers["X-GitHub-Token"] == "secret-gh-token"


def test_greptile_token_precedence(monkeypatch, review_request):
    """Verify GREPTILE_GITHUB_TOKEN takes precedence over GITHUB_TOKEN when both are set."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")

    # Both set -> GREPTILE_GITHUB_TOKEN wins
    monkeypatch.setenv("GITHUB_TOKEN", "github-token-val")
    monkeypatch.setenv("GREPTILE_GITHUB_TOKEN", "greptile-token-val")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY")
    reviewer = GreptileReviewer(config)
    _, headers, _ = reviewer._build_request_payload(review_request)
    assert headers["X-GitHub-Token"] == "greptile-token-val"

    # Only GREPTILE_GITHUB_TOKEN set
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    reviewer_only_g = GreptileReviewer(config)
    _, headers_g, _ = reviewer_only_g._build_request_payload(review_request)
    assert headers_g["X-GitHub-Token"] == "greptile-token-val"

    # Only GITHUB_TOKEN set (fallback)
    monkeypatch.delenv("GREPTILE_GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "github-token-val")
    reviewer_only_gh = GreptileReviewer(config)
    _, headers_gh, _ = reviewer_only_gh._build_request_payload(review_request)
    assert headers_gh["X-GitHub-Token"] == "github-token-val"

    # Both missing -> raises ValueError
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(ValueError, match="GitHub token"):
        GreptileReviewer(config)


@pytest.mark.parametrize(
    "bad_header",
    [
        "Authorization",
        "authorization",
        "AUTHORIZATION",
        "X-GitHub-Token",
        "x-github-token",
        "X-GITHUB-TOKEN",
    ],
)
def test_reviewer_config_rejects_reserved_auth_headers(bad_header):
    """Verify ReviewerConfig rejects reserved authentication headers in extra_headers case-insensitively."""
    with pytest.raises(ValueError, match="Reserved authentication header not allowed"):
        ReviewerConfig(
            name="greptile",
            api_key_env="GREPTILE_API_KEY",
            extra_headers={bad_header: "malicious-override"},
        )


def test_reviewer_config_allows_legitimate_custom_headers():
    """Verify legitimate custom headers in extra_headers remain fully supported."""
    config = ReviewerConfig(
        name="greptile",
        api_key_env="GREPTILE_API_KEY",
        extra_headers={"X-Custom-Header": "custom-value", "X-Request-Id": "req-123"},
    )
    assert config.extra_headers["X-Custom-Header"] == "custom-value"
    assert config.extra_headers["X-Request-Id"] == "req-123"


def test_greptile_base_url_default(monkeypatch, review_request):
    """Verify Greptile defaults to https://api.greptile.com/v2 when base_url is None."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url=None)
    reviewer = GreptileReviewer(config)
    endpoint, _, _ = reviewer._build_request_payload(review_request)
    assert endpoint == "https://api.greptile.com/v2/query"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://api.greptile.com/v2",
        "https://attacker-controlled.com/v2",
        "https://api.greptile.com:8443/v2",
        "https://user:pass@api.greptile.com/v2",
        "https://api.greptile.com/v2?leak=true",
        "https://api.greptile.com/v2#fragment",
        "not-a-url",
        "ftp://api.greptile.com/v2",
        "",
        "   ",
    ],
)
def test_greptile_base_url_rejects_untrusted_or_malformed(monkeypatch, bad_url):
    """Verify Greptile rejects untrusted, HTTP, non-standard port, credentialed, or malformed base URLs."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url=bad_url)
    with pytest.raises(ValueError):
        GreptileReviewer(config)


def test_greptile_trusted_origin_allowlist(monkeypatch, review_request):
    """Verify custom Greptile endpoints are supported only when added to trusted allowlist."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")

    custom_origin = "https://trusted-internal.greptile.com/v2"

    # Without allowlist, should be rejected
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url=custom_origin)
    with pytest.raises(ValueError, match="not in the trusted allowlist"):
        GreptileReviewer(config)

    # Add to trusted allowlist
    GreptileReviewer.add_trusted_origin("https://trusted-internal.greptile.com")

    reviewer = GreptileReviewer(config)
    endpoint, _, _ = reviewer._build_request_payload(review_request)
    assert endpoint == "https://trusted-internal.greptile.com/v2/query"


def test_greptile_base_url_validated_before_credentials(monkeypatch):
    """Verify base_url is validated before checking API key / credentials."""
    monkeypatch.delenv("GREPTILE_API_KEY", raising=False)

    # Even without API key, an untrusted base_url raises ValueError immediately on base_url check
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url="https://evil.com/v2")
    with pytest.raises(ValueError, match="not in the trusted allowlist"):
        GreptileReviewer(config)


@pytest.fixture(autouse=True)
def reset_greptile_allowed_origins():
    """Ensure Greptile trusted origins allowlist is reset after each test for isolation."""
    original = GreptileReviewer._ALLOWED_GREPTILE_ORIGINS.copy()
    yield
    GreptileReviewer._ALLOWED_GREPTILE_ORIGINS = original


@pytest.mark.parametrize(
    "bad_origin",
    [
        "http://trusted.greptile.com",
        "https://user:pass@trusted.greptile.com",
        "https://trusted.greptile.com:8443",
        "https://trusted.greptile.com/subpath",
        "https://trusted.greptile.com?query=1",
        "https://trusted.greptile.com#frag",
        "not-a-url",
        "",
        "   ",
    ],
)
def test_greptile_add_trusted_origin_rejects_invalid(bad_origin):
    """Verify add_trusted_origin rejects non-HTTPS, credentials, ports, paths, query/fragments, and malformed inputs."""
    with pytest.raises(ValueError):
        GreptileReviewer.add_trusted_origin(bad_origin)


def test_greptile_rejected_url_never_invokes_post(monkeypatch, review_request):
    """Verify rejected base URLs never invoke requests.post or transmit credentials."""
    from unittest.mock import patch
    monkeypatch.setenv("GREPTILE_API_KEY", "secret-key-123")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-gh-token")

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url="https://evil.com/v2")

    with patch("requests.Session.post") as mock_post:
        with pytest.raises(ValueError):
            reviewer = GreptileReviewer(config)
            reviewer.review(review_request)
        assert mock_post.call_count == 0


@pytest.mark.parametrize(
    "auth_header",
    [
        "Authorization",
        "authorization",
        "AUTHORIZATION",
        "X-GitHub-Token",
        "x-github-token",
        "X-GITHUB-TOKEN",
    ],
)
def test_reviewer_config_rejects_mixed_case_and_lowercase_auth_override(auth_header):
    """Verify extra_headers rejects authentication header overrides across all case variations."""
    with pytest.raises(ValueError, match="Reserved authentication header not allowed"):
        ReviewerConfig(
            name="greptile",
            api_key_env="GREPTILE_API_KEY",
            extra_headers={auth_header: "forged-token"},
        )


def test_safe_redirect_session_actual_redirect_untrusted():
    from benchmark.real_reviewers import SafeRedirectSession
    import requests
    from requests.adapters import BaseAdapter
    from requests import Response
    from unittest.mock import MagicMock

    class RedirectAdapter(BaseAdapter):
        def send(self, request, **kwargs):
            resp = Response()
            resp.status_code = 302
            resp.url = request.url
            resp.request = request
            resp.headers['Location'] = 'https://evil.com/leak'
            resp.raw = MagicMock()
            return resp

        def close(self):
            pass

    session = SafeRedirectSession(
        initial_origin="https://api.greptile.com/v2/query",
        allowed_redirect_origins={"api.greptile.com"}
    )
    session.mount("https://", RedirectAdapter())

    with pytest.raises(requests.exceptions.HTTPError, match="Redirect to untrusted origin"):
        session.post("https://api.greptile.com/v2/query", json={})


def test_safe_redirect_session_downgrade_rejected():
    from benchmark.real_reviewers import SafeRedirectSession
    import requests
    from requests.adapters import BaseAdapter
    from requests import Response
    from unittest.mock import MagicMock

    class DowngradeAdapter(BaseAdapter):
        def send(self, request, **kwargs):
            resp = Response()
            resp.status_code = 302
            resp.url = request.url
            resp.request = request
            resp.headers['Location'] = 'http://api.greptile.com/v2/query'
            resp.raw = MagicMock()
            return resp

        def close(self):
            pass

    session = SafeRedirectSession(
        initial_origin="https://api.greptile.com/v2/query",
        allowed_redirect_origins={"api.greptile.com"}
    )
    session.mount("https://", DowngradeAdapter())

    with pytest.raises(requests.exceptions.HTTPError, match="non-HTTPS scheme"):
        session.post("https://api.greptile.com/v2/query", json={})


def test_safe_redirect_session_invalid_port_rejected():
    from benchmark.real_reviewers import SafeRedirectSession
    import requests
    from requests.adapters import BaseAdapter
    from requests import Response
    from unittest.mock import MagicMock

    class PortAdapter(BaseAdapter):
        def send(self, request, **kwargs):
            resp = Response()
            resp.status_code = 302
            resp.url = request.url
            resp.request = request
            resp.headers['Location'] = 'https://api.greptile.com:8443/v2/query'
            resp.raw = MagicMock()
            return resp

        def close(self):
            pass

    session = SafeRedirectSession(
        initial_origin="https://api.greptile.com/v2/query",
        allowed_redirect_origins={"api.greptile.com"}
    )
    session.mount("https://", PortAdapter())

    with pytest.raises(requests.exceptions.HTTPError, match="Redirect port must be 443"):
        session.post("https://api.greptile.com/v2/query", json={})


def test_safe_redirect_session_actual_cross_origin_credential_stripping():
    from benchmark.real_reviewers import SafeRedirectSession
    import requests
    from requests.adapters import BaseAdapter
    from requests import Response
    from unittest.mock import MagicMock

    class InspectAdapter(BaseAdapter):
        def __init__(self):
            super().__init__()
            self.requests = []
        def send(self, request, **kwargs):
            self.requests.append(request)
            resp = Response()
            resp.status_code = 302 if len(self.requests) == 1 else 200
            resp.url = request.url
            resp.request = request
            if len(self.requests) == 1:
                resp.headers['Location'] = 'https://other.greptile.com/v2/query'
            else:
                resp._content = b'{"message": "ok"}'
            resp.raw = MagicMock()
            return resp
        def close(self):
            pass

    session2 = SafeRedirectSession(
        initial_origin="https://api.greptile.com/v2/query",
        allowed_redirect_origins={"api.greptile.com", "other.greptile.com"}
    )
    adapter2 = InspectAdapter()
    session2.mount("https://", adapter2)

    session2.post("https://api.greptile.com/v2/query", json={}, headers={"Authorization": "Bearer tok", "X-GitHub-Token": "gh"})

    assert len(adapter2.requests) == 2
    assert "Authorization" in adapter2.requests[0].headers
    assert "Authorization" not in adapter2.requests[1].headers
    assert "X-GitHub-Token" not in adapter2.requests[1].headers


def test_greptile_base_url_rejects_unexpected_path(monkeypatch):
    """Verify Greptile rejects trusted hostnames with unexpected paths like /attacker-controlled-path."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-dummy")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url="https://api.greptile.com/attacker-controlled-path")
    with pytest.raises(ValueError, match="path must be '/v2'"):
        GreptileReviewer(config)


def test_greptile_base_url_allows_valid_v2_path(monkeypatch, review_request):
    """Verify Greptile allows trusted hostnames with valid /v2 path (with or without trailing slash)."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-dummy")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")

    for valid_url in ["https://api.greptile.com/v2", "https://api.greptile.com/v2/"]:
        config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url=valid_url)
        reviewer = GreptileReviewer(config)
        endpoint, _, _ = reviewer._build_request_payload(review_request)
        assert endpoint == "https://api.greptile.com/v2/query"


def test_greptile_rejected_url_never_reaches_session_post(monkeypatch, review_request):
    """Verify rejected URL never reaches session POST or HTTP post method."""
    from unittest.mock import patch
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-dummy")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-gh-token")

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url="https://api.greptile.com/attacker-controlled-path")

    with patch("requests.Session.post") as mock_post:
        with pytest.raises(ValueError):
            reviewer = GreptileReviewer(config)
            reviewer.review(review_request)
        assert mock_post.call_count == 0


def test_greptile_valid_request_uses_trusted_url_and_headers(monkeypatch, review_request):
    """Verify valid request uses trusted URL and expected authentication headers (dummy credentials only)."""
    monkeypatch.setenv("GREPTILE_API_KEY", "dummy-api-key-999")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-github-token-888")

    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url="https://api.greptile.com/v2")
    reviewer = GreptileReviewer(config)

    endpoint, headers, payload = reviewer._build_request_payload(review_request)
    assert endpoint == "https://api.greptile.com/v2/query"
    assert headers["Authorization"] == "Bearer dummy-api-key-999"
    assert headers["X-GitHub-Token"] == "dummy-github-token-888"


@pytest.mark.parametrize(
    "invalid_path_url",
    [
        "https://api.greptile.com/v2//",
        "https://api.greptile.com/v2///",
        "https://api.greptile.com/v3",
        "https://api.greptile.com/v2/extra",
        "https://api.greptile.com/",
        "https://api.greptile.com",
    ],
)
def test_greptile_base_url_rejects_invalid_paths(monkeypatch, invalid_path_url):
    """Verify Greptile rejects paths other than exact /v2 and /v2/."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-dummy")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url=invalid_path_url)
    with pytest.raises(ValueError, match="path must be '/v2'"):
        GreptileReviewer(config)


@pytest.mark.parametrize(
    "userinfo_url",
    [
        "https://@api.greptile.com/v2",
        "https://user:@api.greptile.com/v2",
        "https://:pass@api.greptile.com/v2",
        "https://user:pass@api.greptile.com/v2",
    ],
)
def test_greptile_base_url_rejects_userinfo(monkeypatch, userinfo_url):
    """Verify Greptile rejects embedded URL user-info even when username or password is empty."""
    monkeypatch.setenv("GREPTILE_API_KEY", "test-key-dummy")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    config = ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY", base_url=userinfo_url)
    with pytest.raises(ValueError, match="embedded username or password credentials"):
        GreptileReviewer(config)
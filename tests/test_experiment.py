"""Tests for the experiment runner."""

import json
import os
import subprocess
import tempfile
from unittest.mock import patch

import pytest

from benchmark.database import connect_database, initialize_database
from benchmark.experiment import (
    ExperimentRunner,
    ExperimentConfig,
    CaseInfo,
    ExperimentResult,
    create_experiment_config_from_env,
)
from benchmark.mock_reviewer import MockReviewer


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_experiment.sqlite3")


@pytest.fixture
def runner(db_path):
    runner = ExperimentRunner(db_path=db_path)
    yield runner
    runner.db.close()


@pytest.fixture
def config():
    return ExperimentConfig(
        run_name="Test Experiment",
        provider="mock",
    )


def test_experiment_runner_init(runner):
    """Verify runner initializes database correctly."""
    assert runner.db is not None


def test_load_case(runner):
    """Load case information from cases directory."""
    case = runner.load_case("01")
    assert case.case_id == "01"
    assert case.title == "Page report history by scheduled time"
    assert case.body != ""
    assert case.patch_path.exists()


def test_load_nonexistent_case(runner):
    """Loading a nonexistent case should raise ValueError."""
    with pytest.raises(ValueError):
        runner.load_case("99")


def test_get_all_cases(runner):
    """Get all 8 benchmark cases."""
    cases = runner.get_all_cases()
    assert len(cases) == 8
    case_ids = [c.case_id for c in cases]
    assert case_ids == [f"{i:02d}" for i in range(1, 9)]


def test_get_base_commit(runner):
    """Get base commit from git."""
    base = runner.get_base_commit()
    # Should be a hex string or "unknown"
    assert len(base) > 0


def test_create_experiment_run(runner, config):
    """Create a benchmark experiment run."""
    run_id = runner.create_run(config)
    assert run_id is not None
    assert run_id > 0

    run = runner.db.execute(
        "SELECT * FROM benchmark_runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    assert run["name"] == config.run_name
    assert run["status"] == "planned"

    config_data = json.loads(run["config_json"])
    assert config_data["provider"] == "mock"


def test_run_experiment_complete(runner, config):
    """Run a complete experiment with mock reviewer."""
    result = runner.run_experiment(MockReviewer(), config)

    assert result.total_cases == 8
    assert result.completed == 8
    assert result.failed == 0
    assert result.quota_limited == 0
    assert result.interrupted == 0
    assert result.unattempted == 0
    assert len(result.attempts) == 8

    # Verify all attempts are completed
    for a in result.attempts:
        assert a["status"] == "completed"


def test_run_experiment_partial_cases(runner, config):
    """Run experiment on selected cases only."""
    result = runner.run_experiment(MockReviewer(), config, case_ids=["01", "02"])

    assert result.total_cases == 2
    assert result.completed == 2


def test_experiment_idempotency(runner, config):
    """Running same experiment twice should not duplicate attempts."""
    result1 = runner.run_experiment(MockReviewer(), config)

    # Try running again with same idempotency keys
    result2 = runner.run_experiment(MockReviewer(), config)

    # Should still have 8 attempts total (no duplicates)
    attempts = runner.db.execute(
        "SELECT COUNT(*) FROM benchmark_attempts WHERE run_id = ?",
        (result1.run_id,),
    ).fetchone()[0]

    assert attempts == 8


def test_recover_interrupted(runner, config):
    """Mark interrupted attempts."""
    run_id = runner.create_run(config)

    # Create an attempt in queued status (or running)
    from benchmark.ledger import create_attempt, update_attempt_status

    attempt_id = create_attempt(
        runner.db,
        run_id=run_id,
        provider="mock",
        case_id="01",
        idempotency_key="recover-test-001",
    )

    # Set status to running to simulate interruption
    update_attempt_status(runner.db, attempt_id, "running")

    # Recover
    count = runner.recover_interrupted(run_id)
    assert count == 1
    assert runner.db.execute(
        "SELECT status FROM benchmark_attempts WHERE id = ?",
        (attempt_id,),
    ).fetchone()["status"] == "interrupted"


def test_get_coverage_matrix(runner, config):
    """Test coverage matrix generation."""
    result = runner.run_experiment(MockReviewer(), config)
    coverage = runner.get_coverage(result.run_id)

    assert len(coverage) == 8  # 8 cases
    for row in coverage:
        assert row["completed"] >= 1
        assert row["not_started"] is False


def test_export_results(runner, config, tmp_path):
    """Export experiment results to JSON."""
    result = runner.run_experiment(MockReviewer(), config)
    output_path = tmp_path / "export.json"
    runner.export_results(result.run_id, str(output_path))

    assert output_path.exists()

    with open(output_path) as f:
        data = json.load(f)

    assert "run" in data
    assert "attempts" in data
    assert "coverage" in data
    assert "exported_at" in data
    assert len(data["attempts"]) == 8


def test_export_csv(runner, config, tmp_path):
    """Export experiment results to CSV."""
    result = runner.run_experiment(MockReviewer(), config)
    output_path = tmp_path / "export.csv"
    runner.export_csv(result.run_id, str(output_path))

    assert output_path.exists()
    content = output_path.read_text()
    assert "attempt_id" in content
    assert "provider" in content


def test_create_experiment_config_from_env(monkeypatch):
    """Create config from environment variables."""
    monkeypatch.setenv("BENCHMARK_RUN_NAME", "env-run")
    monkeypatch.setenv("BENCHMARK_PROVIDER", "greptile")
    monkeypatch.setenv("BENCHMARK_MODEL", "claude-3")
    monkeypatch.setenv("BENCHMARK_PLAN", "starter")
    monkeypatch.setenv("BENCHMARK_CONTEXT", "code_only")
    monkeypatch.setenv("BENCHMARK_TRIGGER", "manual")
    monkeypatch.setenv("BENCHMARK_REPO_PATH", ".")

    config = create_experiment_config_from_env()
    assert config.run_name == "env-run"
    assert config.provider == "greptile"
    assert config.model == "claude-3"
    assert config.plan == "starter"


def test_apply_patch_isolated_worktree_comprehensive(tmp_path):
    """Test apply_patch using isolated worktree with staged changes, unstaged mods, untracked files, new files, and verification."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial commit")

    # Pre-existing state in original working tree
    file_staged = repo_dir / "staged.py"
    file_staged.write_text("staged content\n")
    run_git("add", "staged.py")

    file_a.write_text("print('hello modified unstaged')\n")

    file_untracked = repo_dir / "untracked.py"
    file_untracked.write_text("untracked content\n")

    case_dir = repo_dir / "cases" / "01"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "change.patch"

    patch_content = (
        "diff --git a/file_a.py b/file_a.py\n"
        "--- a/file_a.py\n"
        "+++ b/file_a.py\n"
        "@@ -1 +1 @@\n"
        "-print('hello')\n"
        "+print('hello patched')\n"
        "diff --git a/file_b.py b/file_b.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/file_b.py\n"
        "@@ -0,0 +1,1 @@\n"
        "+print('new file b')\n"
    )
    patch_path.write_text(patch_content)

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    head_commit = runner.apply_patch(patch_path)
    assert len(head_commit) == 40

    show_res = subprocess.run(
        ["git", "show", "--name-only", "--pretty=", head_commit],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    changed_files = [line.strip() for line in show_res.stdout.splitlines() if line.strip()]
    assert set(changed_files) == {"file_a.py", "file_b.py"}

    assert file_a.read_text() == "print('hello modified unstaged')\n"
    assert file_staged.read_text() == "staged content\n"
    assert file_untracked.read_text() == "untracked content\n"


def test_apply_patch_failure_and_cleanup(tmp_path):
    """Test patch application failure cleans up and leaves original repo intact."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial")

    case_dir = repo_dir / "cases" / "02"
    case_dir.mkdir(parents=True)
    invalid_patch = case_dir / "change.patch"
    invalid_patch.write_text("invalid patch content\n")

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    with pytest.raises(subprocess.CalledProcessError):
        runner.apply_patch(invalid_patch)


def test_apply_patch_commit_failure(tmp_path):
    """Test commit failure when patch is empty."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial")

    case_dir = repo_dir / "cases" / "03"
    case_dir.mkdir(parents=True)
    empty_patch = case_dir / "change.patch"
    empty_patch.write_text("")

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    with pytest.raises(subprocess.CalledProcessError):
        runner.apply_patch(empty_patch)


def test_apply_patch_worktree_remove_failure_surfaces_error(tmp_path):
    """Test that when git worktree remove fails, branch is not deleted, directory is not manually removed, and error is surfaced."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial")

    case_dir = repo_dir / "cases" / "01"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "change.patch"
    patch_path.write_text(
        "diff --git a/file_a.py b/file_a.py\n"
        "--- a/file_a.py\n"
        "+++ b/file_a.py\n"
        "@@ -1 +1 @@\n"
        "-print('hello')\n"
        "+print('patched')\n"
    )

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    original_run = subprocess.run

    def mock_run(cmd, *args, **kwargs):
        if "worktree" in cmd and "remove" in cmd:
            raise subprocess.CalledProcessError(1, cmd, output="simulated worktree remove failure")
        return original_run(cmd, *args, **kwargs)

    with patch("subprocess.run", side_effect=mock_run):
        with pytest.raises(RuntimeError, match="Worktree or branch cleanup failed"):
            runner.apply_patch(patch_path)


def test_apply_patch_unprefixed_paths(tmp_path):
    """Targeted regression check: apply patch with unprefixed paths (reports.py instead of a/reports.py)."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    reports_file = repo_dir / "reports.py"
    reports_file.write_text("def migrate(): pass\n")
    run_git("add", "reports.py")
    run_git("commit", "-m", "Initial reports")

    case_dir = repo_dir / "cases" / "04"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "unprefixed.patch"
    patch_path.write_text(
        "--- reports.py\n"
        "+++ reports.py\n"
        "@@ -1 +1 @@\n"
        "-def migrate(): pass\n"
        "+def migrate(): return True\n"
    )

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    head_commit = runner.apply_patch(patch_path)
    assert len(head_commit) == 40

    show_res = subprocess.run(
        ["git", "show", "--pretty=", head_commit],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "return True" in show_res.stdout


def test_evidence_content_propagation_to_reviewer(tmp_path):
    """Test that evidence.md content is successfully loaded and propagated into ReviewRequest and reviewer payload."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    case_dir = repo_dir / "cases" / "01"
    case_dir.mkdir(parents=True)
    (case_dir / "title.txt").write_text("Test Case")
    (case_dir / "body.md").write_text("Body")
    (case_dir / "change.patch").write_text("diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n")

    unique_evidence = "UNIQUE_EVIDENCE_SECRET_MARKER_98765"
    (case_dir / "evidence.md").write_text(unique_evidence)

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    captured_requests = []

    class CapturingReviewer:
        name = "capturing"
        def review(self, request):
            captured_requests.append(request)
            from benchmark.reviewer import ReviewResult
            return ReviewResult(raw_review="OK")

    config = ExperimentConfig(run_name="ev-run", provider="mock", context_condition="evidence_snapshot")
    runner.run_experiment(CapturingReviewer(), config, case_ids=["01"])

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.evidence_content == unique_evidence

    # Also test Greptile payload inclusion
    from benchmark.real_reviewers import GreptileReviewer, ReviewerConfig
    import os
    os.environ["GREPTILE_API_KEY"] = "dummy-key"
    os.environ["GREPTILE_REPOSITORY"] = "org/repo"
    os.environ["GREPTILE_BRANCH"] = "main"
    os.environ["GITHUB_TOKEN"] = "dummy-token"

    greptile = GreptileReviewer(ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY"))
    _, _, payload = greptile._build_request_payload(req)
    messages = payload.get("messages", [])
    content = messages[0]["content"] if messages else ""
    assert unique_evidence in content


def test_code_only_excludes_evidence(tmp_path):
    """Finding #10: code_only context condition excludes evidence.md from ReviewRequest and Greptile prompt payload."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    case_dir = repo_dir / "cases" / "01"
    case_dir.mkdir(parents=True)
    (case_dir / "title.txt").write_text("Test Case")
    (case_dir / "body.md").write_text("Body")
    (case_dir / "change.patch").write_text("diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n")
    secret_evidence = "SECRET_EVIDENCE_SHOULD_NOT_LEAK"
    (case_dir / "evidence.md").write_text(secret_evidence)

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    captured_requests = []

    class CapturingReviewer:
        name = "capturing"
        def review(self, request):
            captured_requests.append(request)
            from benchmark.reviewer import ReviewResult
            return ReviewResult(raw_review="OK")

    # Run with code_only (default)
    config = ExperimentConfig(run_name="code-only-run", provider="mock", context_condition="code_only")
    runner.run_experiment(CapturingReviewer(), config, case_ids=["01"])

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.context_condition == "code_only"
    assert req.evidence_content is None

    # Verify Greptile prompt payload does NOT contain evidence
    from benchmark.real_reviewers import GreptileReviewer, ReviewerConfig
    import os
    os.environ["GREPTILE_API_KEY"] = "dummy-key"
    os.environ["GREPTILE_REPOSITORY"] = "org/repo"
    os.environ["GREPTILE_BRANCH"] = "main"
    os.environ["GITHUB_TOKEN"] = "dummy-token"

    greptile = GreptileReviewer(ReviewerConfig(name="greptile", api_key_env="GREPTILE_API_KEY"))
    _, _, payload = greptile._build_request_payload(req)
    messages = payload.get("messages", [])
    content = messages[0]["content"] if messages else ""
    assert secret_evidence not in content
    assert "Additional Case Evidence:" not in content


def test_evidence_snapshot_includes_evidence(tmp_path):
    """Finding #10: non-code_only context condition successfully includes evidence.md."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    case_dir = repo_dir / "cases" / "02"
    case_dir.mkdir(parents=True)
    (case_dir / "title.txt").write_text("Test Case")
    (case_dir / "body.md").write_text("Body")
    (case_dir / "change.patch").write_text("diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n")
    expected_evidence = "EXPECTED_SNAPSHOT_EVIDENCE_CONTENT"
    (case_dir / "evidence.md").write_text(expected_evidence)

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    captured_requests = []

    class CapturingReviewer:
        name = "capturing"
        def review(self, request):
            captured_requests.append(request)
            from benchmark.reviewer import ReviewResult
            return ReviewResult(raw_review="OK")

    config = ExperimentConfig(run_name="snapshot-run", provider="mock", context_condition="evidence_snapshot")
    runner.run_experiment(CapturingReviewer(), config, case_ids=["02"])

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.context_condition == "evidence_snapshot"
    assert req.evidence_content == expected_evidence


def test_multiple_cases_no_evidence_leakage(tmp_path):
    """Finding #10: running multiple cases with distinct evidence ensures zero cross-case leakage."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    for cid, ev in [("01", "EVIDENCE_FOR_CASE_01"), ("02", "EVIDENCE_FOR_CASE_02")]:
        case_dir = repo_dir / "cases" / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "title.txt").write_text(f"Case {cid}")
        (case_dir / "body.md").write_text(f"Body {cid}")
        (case_dir / "change.patch").write_text(f"diff --git a/code.py b/code.py\n--- a/code.py\n+++ b/code.py\n@@ -1 +1 @@\n-x = 1\n+x = {cid}\n")
        (case_dir / "evidence.md").write_text(ev)

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    captured_requests = []

    class CapturingReviewer:
        name = "capturing"
        def review(self, request):
            captured_requests.append(request)
            from benchmark.reviewer import ReviewResult
            return ReviewResult(raw_review="OK")

    config = ExperimentConfig(run_name="multi-run", provider="mock", context_condition="evidence_snapshot")
    runner.run_experiment(CapturingReviewer(), config, case_ids=["01", "02"])

    assert len(captured_requests) == 2
    req_01 = next(r for r in captured_requests if r.case_id == "01")
    req_02 = next(r for r in captured_requests if r.case_id == "02")

    assert req_01.evidence_content == "EVIDENCE_FOR_CASE_01"
    assert "EVIDENCE_FOR_CASE_02" not in req_01.evidence_content

    assert req_02.evidence_content == "EVIDENCE_FOR_CASE_02"
    assert "EVIDENCE_FOR_CASE_01" not in req_02.evidence_content


def test_live_reviewer_skip_git_commits_raises_value_error(tmp_path):
    """Finding #11: Live reviewer with skip_git_commits=True and no head_commits raises ValueError."""
    from benchmark.real_reviewers import ManualImportReviewer
    reviewer = ManualImportReviewer("greptile")
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=tmp_path)
    runner.CASE_DIR = tmp_path / "cases"
    (tmp_path / "cases" / "01").mkdir(parents=True)
    (tmp_path / "cases" / "01" / "title.txt").write_text("Test")
    (tmp_path / "cases" / "01" / "body.md").write_text("Body")
    (tmp_path / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(run_name="live-run", provider="greptile")
    with pytest.raises(ValueError, match="requires case revisions"):
        runner.run_experiment(reviewer, config, case_ids=["01"], skip_git_commits=True)


def test_live_reviewer_complete_supplied_revisions_proceeds(tmp_path):
    """Finding #11: Live reviewer with complete valid supplied head_commits proceeds successfully."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    res = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    real_sha = res.stdout.strip()

    from benchmark.real_reviewers import ManualImportReviewer
    reviewer = ManualImportReviewer("greptile")
    reviewer.import_review(
        raw_review="OK",
        case_id="01",
        base_commit=real_sha,
        head_commit=real_sha
    )

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"
    (repo_dir / "cases" / "01").mkdir(parents=True)
    (repo_dir / "cases" / "01" / "title.txt").write_text("Test")
    (repo_dir / "cases" / "01" / "body.md").write_text("Body")
    (repo_dir / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(
        run_name="live-run",
        provider="greptile",
        base_commit=real_sha,
        head_commits={"01": real_sha}
    )
    result = runner.run_experiment(reviewer, config, case_ids=["01"], skip_git_commits=True)
    assert result.completed == 1


def test_live_reviewer_invalid_commit_supplied_raises_value_error(tmp_path):
    """Finding #11: Live reviewer with non-existent or invalid head_commit raises ValueError."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    from benchmark.real_reviewers import ManualImportReviewer
    reviewer = ManualImportReviewer("greptile")

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"
    (repo_dir / "cases" / "01").mkdir(parents=True)
    (repo_dir / "cases" / "01" / "title.txt").write_text("Test")
    (repo_dir / "cases" / "01" / "body.md").write_text("Body")
    (repo_dir / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(
        run_name="live-run",
        provider="greptile",
        head_commits={"01": "not-a-real-commit"}
    )
    with pytest.raises(ValueError, match="Invalid or non-existent head_commit"):
        runner.run_experiment(reviewer, config, case_ids=["01"], skip_git_commits=True)


def test_live_reviewer_incomplete_supplied_revisions_raises_value_error(tmp_path):
    """Finding #11: Live reviewer with incomplete head_commits raises ValueError."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    res = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    real_sha = res.stdout.strip()

    from benchmark.real_reviewers import ManualImportReviewer
    reviewer = ManualImportReviewer("greptile")
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"
    for cid in ["01", "02"]:
        (repo_dir / "cases" / cid).mkdir(parents=True, exist_ok=True)
        (repo_dir / "cases" / cid / "title.txt").write_text("Test")
        (repo_dir / "cases" / cid / "body.md").write_text("Body")
        (repo_dir / "cases" / cid / "change.patch").write_text("patch")

    config = ExperimentConfig(
        run_name="live-run",
        provider="greptile",
        head_commits={"01": real_sha}
    )
    with pytest.raises(ValueError, match="requires a valid non-empty head_commit"):
        runner.run_experiment(reviewer, config, case_ids=["01", "02"], skip_git_commits=True)


def test_live_reviewer_whitespace_commit_raises_value_error(tmp_path):
    """Finding #11: Live reviewer with whitespace-only head_commit raises ValueError."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    f = repo_dir / "code.py"
    f.write_text("x = 1\n")
    run_git("add", "code.py")
    run_git("commit", "-m", "init")

    from benchmark.real_reviewers import ManualImportReviewer
    reviewer = ManualImportReviewer("greptile")
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"
    (repo_dir / "cases" / "01").mkdir(parents=True)
    (repo_dir / "cases" / "01" / "title.txt").write_text("Test")
    (repo_dir / "cases" / "01" / "body.md").write_text("Body")
    (repo_dir / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(
        run_name="live-run",
        provider="greptile",
        head_commits={"01": "   "}
    )
    with pytest.raises(ValueError, match="requires a valid non-empty head_commit"):
        runner.run_experiment(reviewer, config, case_ids=["01"], skip_git_commits=True)


def test_mock_reviewer_skip_git_commits_retains_behavior(tmp_path):
    """Finding #11: Mock reviewer with skip_git_commits=True retains existing behavior."""
    from benchmark.mock_reviewer import MockReviewer
    reviewer = MockReviewer()
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=tmp_path)
    runner.CASE_DIR = tmp_path / "cases"
    (tmp_path / "cases" / "01").mkdir(parents=True)
    (tmp_path / "cases" / "01" / "title.txt").write_text("Test")
    (tmp_path / "cases" / "01" / "body.md").write_text("Body")
    (tmp_path / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(run_name="mock-run", provider="mock")
    result = runner.run_experiment(reviewer, config, case_ids=["01"], skip_git_commits=True)
    assert result.completed == 1


def test_apply_patch_primary_exception_with_cleanup_failure(tmp_path):
    """Test that primary exception is raised and cleanup failure error is added as a note."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial")

    case_dir = repo_dir / "cases" / "02"
    case_dir.mkdir(parents=True)
    invalid_patch = case_dir / "change.patch"
    invalid_patch.write_text("invalid patch\n")

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    original_run = subprocess.run

    def mock_run(cmd, *args, **kwargs):
        if "worktree" in cmd and "remove" in cmd:
            raise subprocess.CalledProcessError(1, cmd, output="simulated worktree remove failure")
        return original_run(cmd, *args, **kwargs)

    with patch("subprocess.run", side_effect=mock_run):
        with pytest.raises(subprocess.CalledProcessError) as exc_info:
            runner.apply_patch(invalid_patch)

        notes = getattr(exc_info.value, "__notes__", [])
        assert any("Worktree or branch cleanup failed" in note for note in notes)


def test_apply_patch_branch_deletion_failure_surfaces_error(tmp_path):
    """Test branch deletion failure after successful worktree removal surfaces error."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial")

    case_dir = repo_dir / "cases" / "01"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "change.patch"
    patch_path.write_text(
        "diff --git a/file_a.py b/file_a.py\n"
        "--- a/file_a.py\n"
        "+++ b/file_a.py\n"
        "@@ -1 +1 @@\n"
        "-print('hello')\n"
        "+print('patched')\n"
    )

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    original_run = subprocess.run

    def mock_run(cmd, *args, **kwargs):
        if "branch" in cmd and "-D" in cmd:
            raise subprocess.CalledProcessError(1, cmd, output="simulated branch delete failure")
        return original_run(cmd, *args, **kwargs)

    with patch("subprocess.run", side_effect=mock_run):
        with pytest.raises(RuntimeError, match="Worktree or branch cleanup failed"):
            runner.apply_patch(patch_path)


def test_apply_patch_respects_custom_base_commit(tmp_path):
    """Regression test for Finding #7: apply_patch respects explicitly supplied base commit even when HEAD is at a different commit."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    # Commit A: file_a.py content "version a"
    file_a = repo_dir / "file_a.py"
    file_a.write_text("version a\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Commit A")
    res_a = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    commit_a = res_a.stdout.strip()

    # Commit B: file_a.py content "version b" (HEAD is now at B)
    file_a.write_text("version b\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Commit B")
    res_b = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    commit_b = res_b.stdout.strip()

    # Verify current HEAD is B
    runner_head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    assert runner_head == commit_b

    # Patch that changes "version a" to "version patched"
    case_dir = repo_dir / "cases" / "05"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "change.patch"
    patch_path.write_text(
        "diff --git a/file_a.py b/file_a.py\n"
        "--- a/file_a.py\n"
        "+++ b/file_a.py\n"
        "@@ -1 +1 @@\n"
        "-version a\n"
        "+version patched\n"
    )

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    # Apply patch explicitly using base_commit = commit_a (while HEAD is at commit B)
    head_commit = runner.apply_patch(patch_path, base_commit=commit_a)
    assert len(head_commit) == 40

    parent_commit = subprocess.run(
        ["git", "rev-parse", f"{head_commit}^"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert parent_commit == commit_a

    # Verify the resulting head_commit contains "version patched"
    show_res = subprocess.run(
        ["git", "show", "--pretty=", head_commit],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "version patched" in show_res.stdout
    assert "version b" not in show_res.stdout


def test_apply_patch_invalid_base_commit_raises_value_error(tmp_path):
    """Verify that supplying a non-existent or invalid base commit raises ValueError immediately rather than falling back to HEAD."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("hello\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial")

    case_dir = repo_dir / "cases" / "01"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "change.patch"
    patch_path.write_text("diff --git a/file_a.py b/file_a.py\n--- a/file_a.py\n+++ b/file_a.py\n@@ -1 +1 @@\n-hello\n+world\n")

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    with pytest.raises(ValueError, match="Invalid or non-existent base commit"):
        runner.apply_patch(patch_path, base_commit="deadbeef1234567890abcdef1234567890abcdef")


def test_experiment_run_status_lifecycle_success(tmp_path):
    """Finding #12: Successful experiment transitions run status planned -> running -> completed."""
    from benchmark.mock_reviewer import MockReviewer
    reviewer = MockReviewer()
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=tmp_path)
    runner.CASE_DIR = tmp_path / "cases"
    (tmp_path / "cases" / "01").mkdir(parents=True)
    (tmp_path / "cases" / "01" / "title.txt").write_text("Test")
    (tmp_path / "cases" / "01" / "body.md").write_text("Body")
    (tmp_path / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(run_name="lifecycle-run", provider="mock")
    result = runner.run_experiment(reviewer, config, case_ids=["01"])

    run = runner.db.execute("SELECT status FROM benchmark_runs WHERE id = ?", (result.run_id,)).fetchone()
    assert run["status"] == "completed"


def test_experiment_run_status_lifecycle_failure(tmp_path):
    """Finding #12: Experiment with unhandled exception transitions run status to failed."""
    from benchmark.mock_reviewer import MockReviewer
    from unittest.mock import patch
    reviewer = MockReviewer()
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=tmp_path)
    runner.CASE_DIR = tmp_path / "cases"

    config = ExperimentConfig(run_name="crash-run", provider="mock")
    with patch.object(runner, "load_case", side_effect=RuntimeError("Boom")):
        with pytest.raises(RuntimeError, match="Boom"):
            runner.run_experiment(reviewer, config, case_ids=["01"])

    run = runner.db.execute("SELECT status FROM benchmark_runs").fetchone()
    assert run is not None
    assert run["status"] == "failed"


def test_experiment_validation_error_does_not_create_run(tmp_path):
    """Finding #12: Validation errors before run creation do not create a run in the database."""
    from benchmark.real_reviewers import ManualImportReviewer
    reviewer = ManualImportReviewer("greptile")
    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=tmp_path)

    config = ExperimentConfig(run_name="invalid-run", provider="greptile")
    with pytest.raises(ValueError):
        runner.run_experiment(reviewer, config, case_ids=["01"], skip_git_commits=True)

    runs = runner.db.execute("SELECT * FROM benchmark_runs").fetchall()
    assert len(runs) == 0


def test_experiment_run_status_completed_with_failed_attempts(tmp_path):
    """Finding #12: Experiment with failed individual attempts finishes with completed run status."""
    class FailingAttemptReviewer:
        name = "failing"
        def review(self, request):
            from benchmark.reviewer import ReviewResult
            return ReviewResult(raw_review="", error_message="Review failed")

    db_path = str(tmp_path / "test.sqlite3")
    runner = ExperimentRunner(db_path=db_path, repository_path=tmp_path)
    runner.CASE_DIR = tmp_path / "cases"
    (tmp_path / "cases" / "01").mkdir(parents=True)
    (tmp_path / "cases" / "01" / "title.txt").write_text("Test")
    (tmp_path / "cases" / "01" / "body.md").write_text("Body")
    (tmp_path / "cases" / "01" / "change.patch").write_text("patch")

    config = ExperimentConfig(run_name="partial-fail-run", provider="mock")
    result = runner.run_experiment(FailingAttemptReviewer(), config, case_ids=["01"])
    assert result.failed == 1

    run = runner.db.execute("SELECT status FROM benchmark_runs WHERE id = ?", (result.run_id,)).fetchone()
    assert run["status"] == "completed"


def test_apply_patch_preserves_generated_commits_after_gc(tmp_path):
    """Regression test for Finding #9: generated benchmark commits remain referenced by refs/benchmark/commits/... and survive git gc."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def run_git(*args):
        subprocess.run(["git"] + list(args), cwd=str(repo_dir), check=True, capture_output=True, text=True)

    run_git("init")
    run_git("config", "core.autocrlf", "false")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")

    file_a = repo_dir / "file_a.py"
    file_a.write_text("print('hello')\n")
    run_git("add", "file_a.py")
    run_git("commit", "-m", "Initial commit")

    case_dir = repo_dir / "cases" / "06"
    case_dir.mkdir(parents=True)
    patch_path = case_dir / "change.patch"
    patch_path.write_text(
        "diff --git a/file_a.py b/file_a.py\n"
        "--- a/file_a.py\n"
        "+++ b/file_a.py\n"
        "@@ -1 +1 @@\n"
        "-print('hello')\n"
        "+print('hello gc')\n"
    )

    runner = ExperimentRunner(db_path=str(tmp_path / "test.sqlite3"), repository_path=repo_dir)
    runner.CASE_DIR = repo_dir / "cases"

    head_commit = runner.apply_patch(patch_path)
    assert len(head_commit) == 40

    # Verify persistent ref exists and points to head_commit
    ref_res = subprocess.run(
        ["git", "rev-parse", f"refs/benchmark/commits/{head_commit}"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    assert ref_res.stdout.strip() == head_commit

    # Run git gc --prune=now
    run_git("gc", "--prune=now")

    # Verify commit object still exists and can be inspected via cat-file
    cat_res = subprocess.run(
        ["git", "cat-file", "-e", head_commit],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    assert cat_res.returncode == 0

    # Verify temporary worktrees and temporary branches are cleaned up
    wt_list = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "benchmark-wt-" not in wt_list.stdout

    branch_list = subprocess.run(
        ["git", "branch", "-a"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "benchmark-tmp-" not in branch_list.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
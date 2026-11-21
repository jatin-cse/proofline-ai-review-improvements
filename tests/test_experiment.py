"""Tests for the experiment runner."""

import json
import os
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
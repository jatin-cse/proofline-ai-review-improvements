import json
import pytest

from benchmark.console import main


def test_cli_run_review_completes_successfully(tmp_path, capsys):
    database_path = tmp_path / "cli-test.sqlite3"

    run_result = main([
        "--db", str(database_path),
        "create-run",
        "--name", "CLI integration test",
    ])
    assert run_result == 0

    output = capsys.readouterr().out
    run_id = json.loads(output.splitlines()[-1]) if output.strip().startswith("{") else None

    if run_id is None:
        import re
        match = re.search(r"Created benchmark run:\s*(\d+)", output)
        assert match is not None
        run_id = int(match.group(1))
    else:
        run_id = run_id["run_id"]

    result = main([
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "mock",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "cli-test-001",
    ])

    assert result == 0

    review_output = json.loads(capsys.readouterr().out)
    assert review_output["status"] == "completed"
    assert review_output["provider"] == "mock"
    assert review_output["simulated"] is True
    assert review_output["attempt_id"] == 1


def test_cli_run_review_reuses_duplicate_attempt(tmp_path, capsys):
    database_path = tmp_path / "cli-duplicate-test.sqlite3"

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "CLI duplicate test",
    ])
    output = capsys.readouterr().out
    import re
    match = re.search(r"Created benchmark run:\s*(\d+)", output)
    assert match is not None
    run_id = int(match.group(1))

    command = [
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "mock",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "cli-duplicate-001",
    ]

    assert main(command) == 0
    first_output = json.loads(capsys.readouterr().out)

    assert main(command) == 0
    second_output = json.loads(capsys.readouterr().out)

    assert first_output["attempt_id"] == second_output["attempt_id"]

    import sqlite3
    connection = sqlite3.connect(database_path)
    try:
        count = connection.execute(
            "SELECT COUNT(*) FROM benchmark_attempts"
        ).fetchone()[0]
    finally:
        connection.close()

    assert count == 1


def test_cli_grading_success(tmp_path, capsys):
    database_path = tmp_path / "cli-grading-test.sqlite3"
    answer_key_path = tmp_path / "answer_key.json"

    # Create answer key
    from benchmark.grading import create_answer_key_template
    create_answer_key_template(answer_key_path)

    # Create run
    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Grading Test Run",
    ])
    output = capsys.readouterr().out
    import re
    match = re.search(r"Created benchmark run:\s*(\d+)", output)
    assert match is not None
    run_id = int(match.group(1))

    # Run review to get a completed attempt
    main([
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "mock",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "grading-test-001",
    ])
    capsys.readouterr()  # clear output

    # Run CLI grading command
    rc = main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(answer_key_path),
        "--format", "json",
    ])
    assert rc == 0

    grading_output = json.loads(capsys.readouterr().out)
    assert isinstance(grading_output, list)
    assert len(grading_output) == 1
    assert grading_output[0]["case_id"] == "01"


def test_cli_grading_missing_answer_key(tmp_path, capsys):
    database_path = tmp_path / "cli-grading-missing-key.sqlite3"

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Missing Key Test",
    ])
    output = capsys.readouterr().out
    import re
    match = re.search(r"Created benchmark run:\s*(\d+)", output)
    assert match is not None
    run_id = int(match.group(1))

    rc = main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(tmp_path / "nonexistent.json"),
    ])
    assert rc == 1


def test_cli_grading_invalid_run(tmp_path, capsys):
    database_path = tmp_path / "cli-grading-invalid-run.sqlite3"
    answer_key_path = tmp_path / "answer_key.json"
    from benchmark.grading import create_answer_key_template
    create_answer_key_template(answer_key_path)

    rc = main([
        "--db", str(database_path),
        "grading",
        "--run-id", "999",
        "--answer-key", str(answer_key_path),
    ])
    assert rc == 1


def test_cli_run_review_greptile_success(tmp_path, capsys, monkeypatch):
    from unittest.mock import MagicMock, patch
    database_path = tmp_path / "cli-greptile-test.sqlite3"

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "mock-gh-token")

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Greptile CLI test",
    ])
    output = capsys.readouterr().out
    import re
    match = re.search(r"Created benchmark run:\s*(\d+)", output)
    run_id = int(match.group(1))

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "message": "Greptile review finding via CLI.",
        "sources": [],
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.Session.post", return_value=mock_resp) as mock_post:
        result = main([
            "--db", str(database_path),
            "run-review",
            "--run-id", str(run_id),
            "--reviewer", "greptile",
            "--case-id", "01",
            "--repository-path", ".",
            "--base-commit", "abc123",
            "--head-commit", "def456",
            "--key", "greptile-cli-001",
        ])
        assert result == 0
        assert mock_post.called

    review_output = json.loads(capsys.readouterr().out)
    assert review_output["status"] == "completed"
    assert review_output["provider"] == "greptile"
    assert review_output["simulated"] is False
    assert "Greptile review finding" in review_output["raw_review"]

def test_cli_run_review_greptile_quota_limited(tmp_path, capsys, monkeypatch):
    from unittest.mock import MagicMock, patch

    database_path = tmp_path / "cli-greptile-quota-test.sqlite3"

    monkeypatch.setenv("GREPTILE_API_KEY", "test-key")
    monkeypatch.setenv("GREPTILE_REPOSITORY", "org/repo")
    monkeypatch.setenv("GREPTILE_BRANCH", "main")
    monkeypatch.setenv("GITHUB_TOKEN", "mock-gh-token")

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Greptile quota test",
    ])

    import re
    output = capsys.readouterr().out
    run_id = int(re.search(r"Created benchmark run:\s*(\d+)", output).group(1))

    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.raise_for_status.side_effect = __import__(
        "requests"
    ).exceptions.HTTPError("429 Too Many Requests", response=mock_resp)

    with patch("requests.Session.post", return_value=mock_resp):
        result = main([
            "--db", str(database_path),
            "run-review",
            "--run-id", str(run_id),
            "--reviewer", "greptile",
            "--case-id", "01",
            "--repository-path", ".",
            "--base-commit", "abc123",
            "--head-commit", "def456",
            "--key", "greptile-quota-001",
        ])

    review_output = json.loads(capsys.readouterr().out)
    assert review_output["status"] == "quota_limited"
    assert review_output["provider"] == "greptile"
    assert result == 1



def test_cli_run_review_greptile_missing_config(tmp_path, capsys, monkeypatch):
    database_path = tmp_path / "cli-greptile-missing-config.sqlite3"

    monkeypatch.delenv("GREPTILE_API_KEY", raising=False)
    monkeypatch.delenv("GREPTILE_REPOSITORY", raising=False)

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Greptile Missing Config Test",
    ])
    output = capsys.readouterr().out
    import re
    match = re.search(r"Created benchmark run:\s*(\d+)", output)
    run_id = int(match.group(1))

    result = main([
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "greptile",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "greptile-missing-001",
    ])
    assert result == 1
    captured = capsys.readouterr()
    assert "GREPTILE_API_KEY" in captured.err


def test_cli_run_review_coderabbit_missing_config(tmp_path, capsys, monkeypatch):
    database_path = tmp_path / "cli-coderabbit-missing-config.sqlite3"

    monkeypatch.delenv("CODERABBIT_API_KEY", raising=False)

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "CodeRabbit Missing Config Test",
    ])
    output = capsys.readouterr().out
    import re
    match = re.search(r"Created benchmark run:\s*(\d+)", output)
    run_id = int(match.group(1))

    result = main([
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "coderabbit",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "coderabbit-missing-001",
    ])
    assert result == 1
    captured = capsys.readouterr()
    assert "CODERABBIT_API_KEY" in captured.err


def test_cli_grading_export_and_decisions(tmp_path, capsys):
    database_path = tmp_path / "cli-export-decisions.sqlite3"
    answer_key_path = tmp_path / "answer_key.json"

    from benchmark.grading import create_answer_key_template
    create_answer_key_template(answer_key_path)

    # Create run
    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Export Decisions Run",
    ])
    output = capsys.readouterr().out
    import re
    run_id = int(re.search(r"Created benchmark run:\s*(\d+)", output).group(1))

    # Run review
    main([
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "mock",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "export-test-001",
    ])
    capsys.readouterr()

    # Test --export-review
    export_path = tmp_path / "review_template.json"
    rc = main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(answer_key_path),
        "--export-review", str(export_path),
    ])
    assert rc == 0
    assert export_path.exists()
    capsys.readouterr()

    with open(export_path) as f:
        export_data = json.load(f)
    assert "findings" in export_data
    assert len(export_data["findings"]) > 0
    attempt_id = export_data["findings"][0]["attempt_id"]
    finding_idx = export_data["findings"][0]["finding_index"]

    # Test --decisions with unexpected_valid and other classifications
    decisions_path = tmp_path / "decisions.json"
    decisions_data = {
        "decisions": {
            str(attempt_id): {
                str(finding_idx): "unexpected_valid"
            }
        }
    }
    with open(decisions_path, "w") as f:
        json.dump(decisions_data, f)

    rc = main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(answer_key_path),
        "--decisions", str(decisions_path),
        "--format", "json",
    ])
    assert rc == 0
    grading_output = json.loads(capsys.readouterr().out)
    assert grading_output[0]["unexpected_valid_count"] == 1

    # Test summary format with decisions
    main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(answer_key_path),
        "--decisions", str(decisions_path),
        "--format", "summary",
    ])
    summary_out = capsys.readouterr().out
    assert "Unexpected Valid Findings: 1" in summary_out

    # Test markdown format with decisions
    main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(answer_key_path),
        "--decisions", str(decisions_path),
        "--format", "markdown",
    ])
    md_out = capsys.readouterr().out
    assert "Unexpected Valid Findings: 1" in md_out


def test_cli_grading_invalid_decisions_file(tmp_path, capsys):
    database_path = tmp_path / "cli-invalid-decisions.sqlite3"
    answer_key_path = tmp_path / "answer_key.json"
    from benchmark.grading import create_answer_key_template
    create_answer_key_template(answer_key_path)

    main([
        "--db", str(database_path),
        "create-run",
        "--name", "Invalid Decisions Run",
    ])
    output = capsys.readouterr().out
    import re
    run_id = int(re.search(r"Created benchmark run:\s*(\d+)", output).group(1))

    rc = main([
        "--db", str(database_path),
        "run-review",
        "--run-id", str(run_id),
        "--reviewer", "mock",
        "--case-id", "01",
        "--repository-path", ".",
        "--base-commit", "abc123",
        "--head-commit", "def456",
        "--key", "invalid-decisions-001",
    ])
    assert rc == 0
    capsys.readouterr()

    # Nonexistent decisions file
    rc_missing = main([
        "--db", str(database_path),
        "grading",
        "--run-id", str(run_id),
        "--answer-key", str(answer_key_path),
        "--decisions", str(tmp_path / "nonexistent-decisions.json"),
    ])
    assert rc_missing == 1


def test_cli_set_status_rejected_ownership(tmp_path, capsys):
    """Verify that CLI set-status returns exit code 1 and prints an error when update_attempt_status rejects ownership."""
    database_path = tmp_path / "cli-status-rejected.sqlite3"
    main(["--db", str(database_path), "create-run", "--name", "Status Run"])
    output = capsys.readouterr().out
    import re
    run_id = int(re.search(r"Created benchmark run:\s*(\d+)", output).group(1))

    main([
        "--db", str(database_path),
        "add-attempt",
        "--run-id", str(run_id),
        "--provider", "mock",
        "--case-id", "01",
        "--key", "att-01",
    ])
    capsys.readouterr()

    # Claim attempt as worker-A
    import sqlite3
    from benchmark.ledger import claim_attempt
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    claim_attempt(connection, 1, "worker-A", lease_duration_seconds=300)
    connection.close()

    # Try setting status with wrong worker-id
    rc = main([
        "--db", str(database_path),
        "set-status",
        "--attempt-id", "1",
        "--status", "failed",
        "--error", "fatal",
        "--worker-id", "wrong-worker",
        "--lease-generation", "1",
    ])
    assert rc == 1
    captured = capsys.readouterr()
    assert "error" in captured.err.lower() or "rejected" in captured.err.lower()

import json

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
        match = re.search(r"(\d+)", output)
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
    match = re.search(r"(\d+)", output)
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

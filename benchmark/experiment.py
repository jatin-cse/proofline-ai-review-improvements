"""Experiment runner for executing benchmark cases against reviewers."""

import json
import subprocess
import os
import tempfile
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from benchmark.database import connect_database, initialize_database
from benchmark.ledger import (
    create_run,
    create_attempt,
    get_run_attempts,
    get_coverage_matrix,
    update_attempt_status,
    mark_interrupted_attempts,
    update_run_status,
)
from benchmark.reviewer import ReviewRequest, Reviewer
from benchmark.runner import run_review


@dataclass(frozen=True)
class CaseInfo:
    """Information about a benchmark case."""
    case_id: str
    title: str
    body: str
    patch_path: Path
    evidence_path: Path | None = None


@dataclass
class ExperimentConfig:
    """Configuration for a benchmark experiment."""
    run_name: str
    provider: str
    model: str | None = None
    plan: str | None = None
    settings: dict = field(default_factory=dict)
    context_condition: str = "code_only"
    base_commit: str = ""
    head_commits: dict[str, str] = field(default_factory=dict)  # case_id -> commit
    trigger_type: str = "manual"
    notes: str = ""
    repository_path: str = "."


@dataclass
class ExperimentResult:
    """Result of running an experiment."""
    run_id: int
    run_name: str
    provider: str
    total_cases: int
    completed: int
    failed: int
    quota_limited: int
    interrupted: int
    unattempted: int
    attempts: list[dict] = field(default_factory=list)


class ExperimentRunner:
    """Run benchmark experiments against reviewers."""

    CASE_DIR = Path("cases")

    def __init__(self, db_path: str = "benchmark.sqlite3", repository_path: str | Path = "."):
        self.db_path = db_path
        self.repository_path = Path(repository_path)
        self.db = connect_database(db_path)
        initialize_database(self.db)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.db.close()

    def load_case(self, case_id: str) -> CaseInfo:
        """Load case information from the cases directory."""
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Case ID cannot be empty.")
        clean_case_id = case_id.strip()
        case_dir = (self.CASE_DIR / clean_case_id).resolve()
        base_dir = self.CASE_DIR.resolve()
        if not case_dir.is_relative_to(base_dir):
            raise ValueError(f"Invalid case ID (path traversal detected): {case_id}")

        if not case_dir.exists():
            raise ValueError(f"Case {case_id} not found at {case_dir}")

        title_path = case_dir / "title.txt"
        body_path = case_dir / "body.md"
        patch_path = case_dir / "change.patch"
        evidence_path = case_dir / "evidence.md"

        title = title_path.read_text().strip() if title_path.exists() else ""
        body = body_path.read_text().strip() if body_path.exists() else ""
        evidence = evidence_path if evidence_path.exists() else None

        return CaseInfo(
            case_id=case_id,
            title=title,
            body=body,
            patch_path=patch_path,
            evidence_path=evidence,
        )

    def get_all_cases(self) -> list[CaseInfo]:
        """Get all 8 benchmark cases."""
        cases = []
        for i in range(1, 9):
            case_id = f"{i:02d}"
            try:
                cases.append(self.load_case(case_id))
            except ValueError:
                pass
        return cases

    def get_base_commit(self) -> str:
        """Get the current git commit as base."""
        try:
            result = subprocess.run(
                ["git", "-C", str(self.repository_path), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            return "unknown"

    def apply_patch(self, patch_path: Path, base_commit: str | None = None) -> str:
        """Apply a patch in an isolated temporary worktree and return the new commit hash."""
        resolved_base_commit = (
            base_commit if base_commit is not None else self.get_base_commit()
        )

        # Validate that the requested base commit exists in the repository
        try:
            subprocess.run(
                ["git", "-C", str(self.repository_path), "rev-parse", "--verify", f"{resolved_base_commit}^{{commit}}"],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise ValueError(f"Invalid or non-existent base commit '{resolved_base_commit}': {e.stderr.strip()}")

        case_id = patch_path.parent.name
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S%f')
        branch_name = f"benchmark-tmp-{case_id}-{timestamp}"

        worktree_dir = tempfile.mkdtemp(prefix=f"benchmark-wt-{case_id}-")
        worktree_path = Path(worktree_dir)

        exc = None
        try:
            # Create uniquely named temporary branch and worktree based on resolved_base_commit
            subprocess.run(
                ["git", "-C", str(self.repository_path), "worktree", "add", "-b", branch_name, str(worktree_path), resolved_base_commit],
                check=True,
                capture_output=True,
                text=True,
            )

            # Apply the benchmark patch inside the temporary worktree using git apply --index
            subprocess.run(
                ["git", "-C", str(worktree_path), "apply", "--index", str(patch_path.resolve())],
                check=True,
                capture_output=True,
                text=True,
            )

            # Commit only the benchmark patch changes
            subprocess.run(
                ["git", "-C", str(worktree_path), "commit", "-m", f"Apply case {case_id}"],
                check=True,
                capture_output=True,
                text=True,
            )

            # Capture the resulting head_commit with check=True
            result = subprocess.run(
                ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            head_commit = result.stdout.strip()

            # Create a persistent Git reference so git gc does not prune the commit object
            subprocess.run(
                ["git", "-C", str(self.repository_path), "update-ref", f"refs/benchmark/commits/{head_commit}", head_commit],
                check=True,
                capture_output=True,
                text=True,
            )

            return head_commit

        except Exception as e:
            exc = e
            raise

        finally:
            cleanup_error = None
            try:
                subprocess.run(
                    ["git", "-C", str(self.repository_path), "worktree", "remove", "--force", str(worktree_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except Exception as ce:
                cleanup_error = ce

            # Delete the temporary branch ONLY after git worktree remove --force succeeds.
            # If worktree removal failed, retain the temporary branch rather than risk deleting a branch still checked out in a worktree.
            if cleanup_error is None:
                try:
                    subprocess.run(
                        ["git", "-C", str(self.repository_path), "branch", "-D", branch_name],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except Exception as ce:
                    cleanup_error = ce

            if cleanup_error:
                msg = f"Worktree or branch cleanup failed for {branch_name}: {cleanup_error}"
                if exc:
                    if hasattr(exc, "add_note"):
                        exc.add_note(msg)
                else:
                    raise RuntimeError(msg) from cleanup_error

    def prepare_case_commits(self, config: ExperimentConfig, case_ids: list[str] | None = None) -> dict[str, str]:
        """Prepare head commits for all or selected cases by applying patches."""
        base_commit = config.base_commit or self.get_base_commit()
        head_commits = {}

        target_cases = case_ids if case_ids is not None else [f"{i:02d}" for i in range(1, 9)]

        for case_id in target_cases:
            if case_id in config.head_commits:
                head_commits[case_id] = config.head_commits[case_id]
            else:
                case_info = self.load_case(case_id)
                head_commit = self.apply_patch(case_info.patch_path, base_commit=base_commit)
                head_commits[case_id] = head_commit

        return head_commits

    def create_run(self, config: ExperimentConfig) -> int:
        """Create a benchmark run with the given configuration."""
        run_config = {
            "provider": config.provider,
            "model": config.model,
            "plan": config.plan,
            "settings": config.settings,
            "context_condition": config.context_condition,
            "base_commit": config.base_commit or self.get_base_commit(),
            "trigger_type": config.trigger_type,
        }

        run_id = create_run(
            self.db,
            config.run_name,
            config=run_config,
            notes=config.notes,
        )
        return run_id

    def run_case(
        self,
        reviewer: Reviewer,
        run_id: int,
        case_info: CaseInfo,
        base_commit: str,
        head_commit: str,
        idempotency_key: str,
        trigger_type: str = "manual",
        context_condition: str = "code_only",
    ) -> int:
        """Run a single case through the reviewer."""
        evidence_content = None
        if context_condition != "code_only" and case_info.evidence_path and case_info.evidence_path.exists():
            try:
                evidence_content = case_info.evidence_path.read_text(encoding="utf-8")
            except Exception:
                evidence_content = None

        request = ReviewRequest(
            case_id=case_info.case_id,
            repository_path=str(self.repository_path),
            base_commit=base_commit,
            head_commit=head_commit,
            context_condition=context_condition,
            evidence_content=evidence_content,
        )

        attempt_id = run_review(
            connection=self.db,
            reviewer=reviewer,
            run_id=run_id,
            request=request,
            idempotency_key=idempotency_key,
            base_commit=base_commit,
            head_commit=head_commit,
            trigger_type=trigger_type,
        )

        return attempt_id

    def run_experiment(
        self,
        reviewer: Reviewer,
        config: ExperimentConfig,
        case_ids: list[str] | None = None,
        skip_git_commits: bool = True,
    ) -> ExperimentResult:
        """Run a complete experiment across all or selected cases.

        Args:
            reviewer: The reviewer to run cases through.
            config: Experiment configuration.
            case_ids: Optional list of case IDs to run. Defaults to all 8.
            skip_git_commits: If True, do not attempt to derive head commits from
                git patches. Defaults to True for safety unless head_commits are supplied.
        """
        # Prepare base commit
        if not config.base_commit:
            config.base_commit = self.get_base_commit()

        # Determine which cases to run
        if case_ids is None:
            case_ids = [f"{i:02d}" for i in range(1, 9)]

        is_real_reviewer = False
        try:
            from benchmark.real_reviewers import BaseRealReviewer
            is_real_reviewer = isinstance(reviewer, BaseRealReviewer)
        except ImportError:
            pass

        # Determine head commits:
        if config.head_commits:
            head_commits = dict(config.head_commits)
        elif skip_git_commits:
            if is_real_reviewer:
                raise ValueError(
                    f"Real reviewer '{reviewer.name}' requires case revisions (head_commits), but skip_git_commits=True and no head_commits were supplied. Set skip_git_commits=False or provide head_commits."
                )
            head_commits = {}
        else:
            head_commits = self.prepare_case_commits(config, case_ids=case_ids)

        if is_real_reviewer:
            for case_id in case_ids:
                if case_id not in head_commits or not head_commits[case_id] or not str(head_commits[case_id]).strip():
                    raise ValueError(
                        f"Real reviewer '{reviewer.name}' requires a valid non-empty head_commit for case '{case_id}', but none was supplied."
                    )
                rev = str(head_commits[case_id]).strip()
                try:
                    subprocess.run(
                        ["git", "-C", str(self.repository_path), "rev-parse", "--verify", f"{rev}^{{commit}}"],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except subprocess.CalledProcessError as e:
                    raise ValueError(
                        f"Invalid or non-existent head_commit '{rev}' for case '{case_id}': {e.stderr.strip()}"
                    )

        # Create the run
        run_id = self.create_run(config)

        update_run_status(self.db, run_id, "running")

        try:
            # Run each case
            for case_id in case_ids:
                case_info = self.load_case(case_id)
                head_commit = head_commits.get(case_id, "")

                base_c = config.base_commit or self.get_base_commit()
                head_c = head_commit or ""
                idempotency_key = f"{config.provider}-{case_id}-{config.run_name}-{base_c[:7]}-{head_c[:7]}"

                self.run_case(
                    reviewer=reviewer,
                    run_id=run_id,
                    case_info=case_info,
                    base_commit=config.base_commit,
                    head_commit=head_commit,
                    idempotency_key=idempotency_key,
                    trigger_type=config.trigger_type,
                    context_condition=config.context_condition,
                )

            # Generate result summary
            attempts = get_run_attempts(self.db, run_id)
            completed = sum(1 for a in attempts if a["status"] == "completed")
            failed = sum(1 for a in attempts if a["status"] == "failed")
            quota_limited = sum(1 for a in attempts if a["status"] == "quota_limited")
            interrupted = sum(1 for a in attempts if a["status"] == "interrupted")
            unattempted = sum(1 for a in attempts if a["status"] == "unattempted")

            update_run_status(self.db, run_id, "completed")

            return ExperimentResult(
                run_id=run_id,
                run_name=config.run_name,
                provider=config.provider,
                total_cases=len(case_ids),
                completed=completed,
                failed=failed,
                quota_limited=quota_limited,
                interrupted=interrupted,
                unattempted=unattempted,
                attempts=[dict(a) for a in attempts],
            )
        except Exception as e:
            try:
                update_run_status(self.db, run_id, "failed")
            except Exception as status_err:
                if hasattr(e, "add_note"):
                    e.add_note(f"Failed to update run status to failed: {status_err}")
            raise

    def recover_interrupted(self, run_id: int) -> int:
        """Mark interrupted attempts and return count."""
        return mark_interrupted_attempts(self.db, run_id)

    def get_coverage(self, run_id: int) -> list[dict]:
        """Get coverage matrix for a run."""
        matrix = get_coverage_matrix(self.db, run_id)
        return [dict(row) for row in matrix]

    def export_results(self, run_id: int, output_path: str | Path):
        """Export experiment results to JSON."""
        run = self.db.execute("SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone()
        attempts = get_run_attempts(self.db, run_id)
        coverage = self.get_coverage(run_id)

        export_data = {
            "run": dict(run) if run else None,
            "attempts": [dict(a) for a in attempts],
            "coverage": coverage,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)

        print(f"Exported results to {output_path}")

    def export_csv(self, run_id: int, output_path: str | Path):
        """Export experiment results to CSV."""
        import csv
        from benchmark.reporting import _sanitize_csv_value

        attempts = get_run_attempts(self.db, run_id)

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "attempt_id", "run_id", "provider", "case_id", "context_condition",
                "base_commit", "head_commit", "attempt_kind", "trigger_type",
                "model", "plan", "status", "created_at", "started_at", "finished_at",
                "raw_review", "error_message", "external_review_url",
            ])

            for a in attempts:
                writer.writerow([
                    _sanitize_csv_value(a["id"]),
                    _sanitize_csv_value(a["run_id"]),
                    _sanitize_csv_value(a["provider"]),
                    _sanitize_csv_value(a["case_id"]),
                    _sanitize_csv_value(a["context_condition"]),
                    _sanitize_csv_value(a["base_commit"]),
                    _sanitize_csv_value(a["head_commit"]),
                    _sanitize_csv_value(a["attempt_kind"]),
                    _sanitize_csv_value(a["trigger_type"]),
                    _sanitize_csv_value(a["model"]),
                    _sanitize_csv_value(a["plan"]),
                    _sanitize_csv_value(a["status"]),
                    _sanitize_csv_value(a["created_at"]),
                    _sanitize_csv_value(a["started_at"]),
                    _sanitize_csv_value(a["finished_at"]),
                    _sanitize_csv_value(a["raw_review"]),
                    _sanitize_csv_value(a["error_message"]),
                    _sanitize_csv_value(a["external_review_url"]),
                ])

        print(f"Exported CSV to {output_path}")


def create_experiment_config_from_env() -> ExperimentConfig:
    """Create experiment configuration from environment variables."""
    return ExperimentConfig(
        run_name=os.environ.get("BENCHMARK_RUN_NAME", "benchmark-run"),
        provider=os.environ.get("BENCHMARK_PROVIDER", "unknown"),
        model=os.environ.get("BENCHMARK_MODEL"),
        plan=os.environ.get("BENCHMARK_PLAN"),
        context_condition=os.environ.get("BENCHMARK_CONTEXT", "code_only"),
        trigger_type=os.environ.get("BENCHMARK_TRIGGER", "manual"),
        repository_path=os.environ.get("BENCHMARK_REPO_PATH", "."),
        notes=os.environ.get("BENCHMARK_NOTES", ""),
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m benchmark.experiment <command> [args]")
        print("Commands: run, recover, coverage, export, export-csv")
        sys.exit(1)

    command = sys.argv[1]

    with ExperimentRunner() as runner:
        if command == "run":
            if len(sys.argv) < 4:
                print("Usage: python -m benchmark.experiment run <provider> <run_name> [case_ids...]")
                sys.exit(1)

            provider = sys.argv[2]
            run_name = sys.argv[3]
            case_ids = sys.argv[4:] if len(sys.argv) > 4 else None

            # Import mock reviewer for testing
            from benchmark.mock_reviewer import MockReviewer

            config = ExperimentConfig(
                run_name=run_name,
                provider=provider,
            )

            result = runner.run_experiment(MockReviewer(), config, case_ids)
            print(f"Run {result.run_id}: {result.completed}/{result.total_cases} completed")

        elif command == "coverage":
            if len(sys.argv) < 3:
                print("Usage: python -m benchmark.experiment coverage <run_id>")
                sys.exit(1)

            run_id = int(sys.argv[2])
            coverage = runner.get_coverage(run_id)
            print(json.dumps(coverage, indent=2))

        elif command == "export":
            if len(sys.argv) < 4:
                print("Usage: python -m benchmark.experiment export <run_id> <output.json>")
                sys.exit(1)

            run_id = int(sys.argv[2])
            output = sys.argv[3]
            runner.export_results(run_id, output)

        elif command == "export-csv":
            if len(sys.argv) < 4:
                print("Usage: python -m benchmark.experiment export-csv <run_id> <output.csv>")
                sys.exit(1)

            run_id = int(sys.argv[2])
            output = sys.argv[3]
            runner.export_csv(run_id, output)

        elif command == "recover":
            if len(sys.argv) < 3:
                print("Usage: python -m benchmark.experiment recover <run_id>")
                sys.exit(1)

            run_id = int(sys.argv[2])
            count = runner.recover_interrupted(run_id)
            print(f"Recovered {count} interrupted attempts")

        else:
            print(f"Unknown command: {command}")
            sys.exit(1)
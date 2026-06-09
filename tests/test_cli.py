"""
Tests for the foldchain CLI (foldchain.cli).

Uses typer.testing.CliRunner to exercise the CLI without spawning subprocesses.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from foldchain.cli import app

runner = CliRunner()


class TestRunCommand:
    def test_run_stub_pipeline_exits_zero(self, pipeline_stub_yaml: Path, tmp_path: Path):
        result = runner.invoke(app, ["run", str(pipeline_stub_yaml)])
        assert result.exit_code == 0, f"CLI exited {result.exit_code}: {result.output}"

    def test_run_nonexistent_pipeline_exits_nonzero(self, tmp_path: Path):
        result = runner.invoke(app, ["run", str(tmp_path / "ghost.yaml")])
        assert result.exit_code != 0
        assert "not found" in result.output.lower() or "error" in result.output.lower()

    def test_dry_run_flag_succeeds(self, pipeline_stub_yaml: Path):
        result = runner.invoke(app, ["run", str(pipeline_stub_yaml), "--dry-run"])
        assert result.exit_code == 0

    def test_run_with_explicit_run_id(self, pipeline_stub_yaml: Path, tmp_path: Path):
        result = runner.invoke(app, ["run", str(pipeline_stub_yaml), "--run-id", "myrun01"])
        assert result.exit_code == 0
        assert "myrun01" in result.output

    def test_run_pipeline_with_cycle_exits_nonzero(self, pipeline_with_cycle_yaml: Path):
        result = runner.invoke(app, ["run", str(pipeline_with_cycle_yaml)])
        assert result.exit_code != 0


class TestValidateCommand:
    def test_validate_valid_pipeline(self, pipeline_stub_yaml: Path):
        result = runner.invoke(app, ["validate", str(pipeline_stub_yaml)])
        assert result.exit_code == 0
        assert "valid" in result.output.lower()

    def test_validate_invalid_pipeline_exits_nonzero(self, tmp_path: Path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("not_a_valid_pipeline: true")
        result = runner.invoke(app, ["validate", str(bad)])
        assert result.exit_code != 0

    def test_validate_missing_file_exits_nonzero(self, tmp_path: Path):
        result = runner.invoke(app, ["validate", str(tmp_path / "missing.yaml")])
        assert result.exit_code != 0


class TestStagesCommand:
    def test_stages_lists_built_in_tools(self):
        result = runner.invoke(app, ["stages"])
        assert result.exit_code == 0
        # All built-in tools should appear
        for tool in ["esmfold", "vina", "diffdock", "gnina", "ranker"]:
            assert tool in result.output, f"'{tool}' not found in stages output"


class TestHwCommand:
    def test_hw_exits_zero(self):
        result = runner.invoke(app, ["hw"])
        assert result.exit_code == 0
        assert "CPU" in result.output or "core" in result.output.lower()


class TestResultsCommand:
    def test_results_existing_run(self, pipeline_stub_yaml: Path, tmp_path: Path):
        # First run the pipeline to create a manifest
        results_root = str(tmp_path / "results_r")
        run_result = runner.invoke(
            app,
            ["run", str(pipeline_stub_yaml), "--run-id", "inspectme"],
        )
        # Extract storage root from the pipeline file
        import yaml
        pipeline_data = yaml.safe_load(Path(pipeline_stub_yaml).read_text())
        storage_root = pipeline_data["storage"]["root"]

        result = runner.invoke(
            app, ["results", "inspectme", "--storage-root", storage_root]
        )
        # Should find and display the manifest
        assert result.exit_code == 0
        assert "inspectme" in result.output or "kinase" in result.output or "test" in result.output

    def test_results_missing_run_exits_nonzero(self, tmp_path: Path):
        result = runner.invoke(
            app,
            ["results", "nonexistentrun", "--storage-root", str(tmp_path / "nowhere")],
        )
        assert result.exit_code != 0

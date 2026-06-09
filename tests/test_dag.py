"""
Tests for foldchain.core.dag — DAG resolution, input reference substitution,
caching, and end-to-end mocked pipeline execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from foldchain.core.dag import DAGExecutor, _resolve_string, load_pipeline
from foldchain.schemas import PipelineConfig, StageConfig


# ---------------------------------------------------------------------------
# load_pipeline
# ---------------------------------------------------------------------------

class TestLoadPipeline:
    def test_load_valid_yaml(self, pipeline_stub_yaml: Path):
        cfg = load_pipeline(pipeline_stub_yaml)
        assert cfg.name == "test-stub-pipeline"
        assert len(cfg.stages) == 4

    def test_load_missing_file(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_pipeline(tmp_path / "nonexistent.yaml")

    def test_load_unsupported_extension(self, tmp_path: Path):
        bad = tmp_path / "pipeline.toml"
        bad.write_text("")
        with pytest.raises(ValueError, match="Unsupported"):
            load_pipeline(bad)

    def test_load_duplicate_stage_names(self, tmp_path: Path):
        data = {
            "name": "dup-test",
            "stages": [
                {"name": "a", "tool": "vina", "inputs": {}, "params": {}},
                {"name": "a", "tool": "gnina", "inputs": {}, "params": {}},
            ],
        }
        p = tmp_path / "dup.yaml"
        p.write_text(yaml.dump(data))
        with pytest.raises(ValueError, match="Duplicate"):
            load_pipeline(p)

    def test_load_unknown_dependency(self, pipeline_missing_dep_yaml: Path):
        with pytest.raises(ValueError, match="unknown stage"):
            load_pipeline(pipeline_missing_dep_yaml)


# ---------------------------------------------------------------------------
# DAG topological sort
# ---------------------------------------------------------------------------

class TestTopologicalSort:
    def _make_executor(self, stages: list[dict], tmp_path: Path) -> DAGExecutor:
        cfg = PipelineConfig(
            name="test",
            work_dir=str(tmp_path / "run"),
            stages=[StageConfig(**s) for s in stages],
        )
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        return DAGExecutor(cfg, work_dir=tmp_path / "run", storage=storage)

    def test_linear_order(self, tmp_path: Path):
        stages = [
            {"name": "c", "tool": "ranker", "depends_on": ["b"], "inputs": {}, "params": {}},
            {"name": "a", "tool": "esmfold", "depends_on": [], "inputs": {}, "params": {}},
            {"name": "b", "tool": "vina", "depends_on": ["a"], "inputs": {}, "params": {}},
        ]
        executor = self._make_executor(stages, tmp_path)
        ordered = executor._topological_sort()
        names = [s.name for s in ordered]
        assert names.index("a") < names.index("b")
        assert names.index("b") < names.index("c")

    def test_cycle_raises(self, pipeline_with_cycle_yaml: Path, tmp_path: Path):
        # Cycles are caught during topological sort in the DAG executor
        cfg = load_pipeline(pipeline_with_cycle_yaml)
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        executor = DAGExecutor(cfg, work_dir=tmp_path / "run", storage=storage)
        with pytest.raises(ValueError, match="cycle"):
            executor._topological_sort()

    def test_independent_stages_both_present(self, tmp_path: Path):
        stages = [
            {"name": "a", "tool": "esmfold", "depends_on": [], "inputs": {}, "params": {}},
            {"name": "b", "tool": "vina", "depends_on": [], "inputs": {}, "params": {}},
        ]
        executor = self._make_executor(stages, tmp_path)
        ordered = executor._topological_sort()
        assert len(ordered) == 2


# ---------------------------------------------------------------------------
# Input reference resolution
# ---------------------------------------------------------------------------

class TestInputResolution:
    def test_resolve_simple_ref(self):
        outputs = {"fold": {"structure_pdb": "/tmp/protein.pdb"}}
        result = _resolve_string("{{fold.structure_pdb}}", outputs, "dock")
        assert result == "/tmp/protein.pdb"

    def test_resolve_multiple_refs(self):
        outputs = {
            "fold": {"structure_pdb": "/prot.pdb"},
            "dock": {"poses_sdf": "/poses.sdf"},
        }
        result = _resolve_string(
            "receptor={{fold.structure_pdb}},poses={{dock.poses_sdf}}", outputs, "rescore"
        )
        assert result == "receptor=/prot.pdb,poses=/poses.sdf"

    def test_missing_stage_raises(self):
        with pytest.raises(ValueError, match="not produced outputs"):
            _resolve_string("{{nonexistent.key}}", {}, "some_stage")

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="did not output"):
            _resolve_string("{{fold.bad_key}}", {"fold": {"structure_pdb": "/x.pdb"}}, "dock")

    def test_plain_string_unchanged(self):
        result = _resolve_string("ligands.sdf", {}, "dock")
        assert result == "ligands.sdf"


# ---------------------------------------------------------------------------
# Full mocked pipeline run
# ---------------------------------------------------------------------------

class TestFullPipelineRun:
    def test_stub_pipeline_succeeds(self, pipeline_stub_yaml: Path, tmp_path: Path):
        cfg = load_pipeline(pipeline_stub_yaml)
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        executor = DAGExecutor(cfg, work_dir=tmp_path / "work", storage=storage)
        manifest = executor.run("testrun1")

        assert manifest.status == "success"
        assert len(manifest.stages) == 4

        # All stages should succeed
        for stage_result in manifest.stages:
            assert stage_result.status in ("success", "cached"), (
                f"Stage '{stage_result.stage_name}' had status '{stage_result.status}': {stage_result.error}"
            )

    def test_fold_output_propagates_to_dock(self, pipeline_stub_yaml: Path, tmp_path: Path):
        cfg = load_pipeline(pipeline_stub_yaml)
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        executor = DAGExecutor(cfg, work_dir=tmp_path / "work", storage=storage)
        executor.run("testrun2")

        # fold output should have been resolved into dock
        fold_out = executor._outputs.get("fold", {})
        assert "structure_pdb" in fold_out

    def test_dry_run_skips_all_stages(self, pipeline_stub_yaml: Path, tmp_path: Path):
        cfg = load_pipeline(pipeline_stub_yaml)
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        executor = DAGExecutor(cfg, work_dir=tmp_path / "work", storage=storage, dry_run=True)
        manifest = executor.run("dryrun1")

        assert manifest.status == "success"
        for r in manifest.stages:
            assert r.status == "skipped"

    def test_manifest_written_to_storage(self, pipeline_stub_yaml: Path, tmp_path: Path):
        cfg = load_pipeline(pipeline_stub_yaml)
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        executor = DAGExecutor(cfg, work_dir=tmp_path / "work", storage=storage)
        manifest = executor.run("persistrun")

        loaded = storage.load_manifest("persistrun")
        assert loaded is not None
        assert loaded["pipeline_name"] == "test-stub-pipeline"
        assert loaded["status"] == "success"

    def test_validate_warnings_for_missing_tool(self, tmp_path: Path):
        data = {
            "name": "bad-tool",
            "work_dir": str(tmp_path / "run"),
            "stages": [
                {"name": "s1", "tool": "nonexistent_tool", "inputs": {}, "params": {}},
            ],
        }
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.dump(data))
        cfg = load_pipeline(p)
        from foldchain.core.storage import StorageBackend
        from foldchain.schemas import StorageConfig
        storage = StorageBackend(StorageConfig(root=str(tmp_path / "results")))
        executor = DAGExecutor(cfg, work_dir=tmp_path / "work", storage=storage)
        warnings = executor.validate()
        assert any("nonexistent_tool" in w for w in warnings)

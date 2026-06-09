"""
Shared pytest fixtures for foldchain tests.

No real GPU, Docker, or network access required.
All fixtures use tmp_path and mock objects.
"""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

# ---------------------------------------------------------------------------
# Minimal PDB fixture (CDK2-like, 5 residues, fictitious coordinates)
# ---------------------------------------------------------------------------

MINIMAL_PDB = textwrap.dedent("""\
    ATOM      1  N   MET A   1       1.000   2.000   3.000  1.00  0.00           N
    ATOM      2  CA  MET A   1       1.540   2.000   4.400  1.00  0.00           C
    ATOM      3  C   MET A   1       2.900   2.700   4.400  1.00  0.00           C
    ATOM      4  N   LYS A   2       3.800   2.200   5.200  1.00  0.00           N
    ATOM      5  CA  LYS A   2       5.200   2.500   5.200  1.00  0.00           C
    ATOM      6  C   LYS A   2       5.600   3.000   6.600  1.00  0.00           C
    ATOM      7  N   LEU A   3       6.800   2.700   7.100  1.00  0.00           N
    ATOM      8  CA  LEU A   3       7.300   3.100   8.400  1.00  0.00           C
    END
""")

MINIMAL_SDF = textwrap.dedent("""\
    staurosporine
      foldchain test

      0  0  0  0  0  0  0  0  0  0  0
    M  END
    > <Docking_Score>
    -9.2

    $$$$
""")

MINIMAL_SCORES_CSV = "ligand_id,pose,score_kcal_mol\nstaurosporine,1,-9.2\nstaurosporine,2,-8.7\n"


# ---------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def receptor_pdb(tmp_path: Path) -> Path:
    p = tmp_path / "receptor.pdb"
    p.write_text(MINIMAL_PDB)
    return p


@pytest.fixture()
def ligands_sdf(tmp_path: Path) -> Path:
    p = tmp_path / "ligands.sdf"
    p.write_text(MINIMAL_SDF)
    return p


@pytest.fixture()
def scores_csv(tmp_path: Path) -> Path:
    p = tmp_path / "scores.csv"
    p.write_text(MINIMAL_SCORES_CSV)
    return p


# ---------------------------------------------------------------------------
# Pipeline YAML fixtures
# ---------------------------------------------------------------------------

def _write_yaml(tmp_path: Path, name: str, data: dict) -> Path:
    p = tmp_path / name
    p.write_text(yaml.dump(data))
    return p


@pytest.fixture()
def pipeline_stub_yaml(tmp_path: Path, receptor_pdb: Path, ligands_sdf: Path) -> Path:
    """Minimal stub pipeline: fold(stub) -> vina(mock) -> gnina(mock) -> ranker."""
    data = {
        "version": "1.0",
        "name": "test-stub-pipeline",
        "work_dir": str(tmp_path / "run"),
        "storage": {"backend": "local", "root": str(tmp_path / "results")},
        "stages": [
            {
                "name": "fold",
                "tool": "esmfold",
                "inputs": {"pdb_path": str(receptor_pdb)},
                "params": {"mode": "stub"},
            },
            {
                "name": "dock",
                "tool": "vina",
                "depends_on": ["fold"],
                "inputs": {
                    "receptor": "{{fold.structure_pdb}}",
                    "ligands": str(ligands_sdf),
                },
                "params": {"mock": True},
            },
            {
                "name": "rescore",
                "tool": "gnina",
                "depends_on": ["dock"],
                "inputs": {
                    "receptor": "{{fold.structure_pdb}}",
                    "poses": "{{dock.poses_sdf}}",
                },
                "params": {"mock": True},
            },
            {
                "name": "rank",
                "tool": "ranker",
                "depends_on": ["rescore"],
                "inputs": {"scores": "{{rescore.scores_csv}}"},
                "params": {"top_n": 5, "output_format": "csv"},
            },
        ],
    }
    return _write_yaml(tmp_path, "test_pipeline.yaml", data)


@pytest.fixture()
def pipeline_with_cycle_yaml(tmp_path: Path) -> Path:
    """Pipeline with a dependency cycle — should fail validation."""
    data = {
        "version": "1.0",
        "name": "cyclic-pipeline",
        "work_dir": str(tmp_path / "run"),
        "stages": [
            {"name": "a", "tool": "vina", "depends_on": ["b"], "inputs": {}, "params": {}},
            {"name": "b", "tool": "gnina", "depends_on": ["a"], "inputs": {}, "params": {}},
        ],
    }
    return _write_yaml(tmp_path, "cycle_pipeline.yaml", data)


@pytest.fixture()
def pipeline_missing_dep_yaml(tmp_path: Path) -> Path:
    data = {
        "version": "1.0",
        "name": "bad-dep-pipeline",
        "work_dir": str(tmp_path / "run"),
        "stages": [
            {"name": "a", "tool": "vina", "depends_on": ["nonexistent"], "inputs": {}, "params": {}},
        ],
    }
    return _write_yaml(tmp_path, "bad_dep.yaml", data)


# ---------------------------------------------------------------------------
# Mock storage
# ---------------------------------------------------------------------------

@pytest.fixture()
def local_storage(tmp_path: Path):
    """A real local StorageBackend pointed at tmp_path."""
    from foldchain.core.storage import StorageBackend
    from foldchain.schemas import StorageConfig

    return StorageBackend(StorageConfig(backend="local", root=str(tmp_path / "results")))


# ---------------------------------------------------------------------------
# Mock run context
# ---------------------------------------------------------------------------

@pytest.fixture()
def run_ctx(tmp_path: Path, local_storage):
    from foldchain.core.stage import RunContext
    from foldchain.schemas import HardwareInfo

    hw = HardwareInfo(cpu_count=4, total_ram_gb=16.0, gpu_available=False)
    ctx = RunContext(
        run_id="test0001",
        work_dir=tmp_path / "work",
        storage=local_storage,
        hw_info=hw,
        dry_run=False,
    )
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    return ctx


# ---------------------------------------------------------------------------
# Environment mock: activate mock mode for all stages
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_stage_env(monkeypatch):
    """Set FOLDCHAIN_MOCK_* env vars so stages skip real tool execution in tests."""
    monkeypatch.setenv("FOLDCHAIN_MOCK_DOCK", "1")
    monkeypatch.setenv("FOLDCHAIN_MOCK_RESCORE", "1")

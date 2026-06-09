"""
Tests for individual stages: FoldStage, VinaDockStage, DiffDockStage,
GninaRescoreStage, RankStage.

All tests run in CPU/mock mode — no GPU or Docker required.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from foldchain.schemas import StageConfig
from foldchain.stages.dock import VinaDockStage, DiffDockStage
from foldchain.stages.fold import FoldStage
from foldchain.stages.rank import RankStage
from foldchain.stages.rescore import GninaRescoreStage


def _stage_cfg(name: str, tool: str, params: dict = None) -> StageConfig:
    return StageConfig(name=name, tool=tool, params=params or {})


# ---------------------------------------------------------------------------
# FoldStage
# ---------------------------------------------------------------------------

class TestFoldStage:
    def test_stub_mode_copies_pdb(self, receptor_pdb: Path, run_ctx, tmp_path: Path):
        stage = FoldStage()
        cfg = _stage_cfg("fold", "esmfold", {"mode": "stub"})
        out = stage.run({"pdb_path": str(receptor_pdb)}, cfg, run_ctx)

        assert "structure_pdb" in out
        pdb = Path(out["structure_pdb"])
        assert pdb.exists()
        assert pdb.stat().st_size > 0

    def test_stub_mode_counts_residues(self, receptor_pdb: Path, run_ctx):
        stage = FoldStage()
        cfg = _stage_cfg("fold", "esmfold", {"mode": "stub"})
        out = stage.run({"pdb_path": str(receptor_pdb)}, cfg, run_ctx)
        # MINIMAL_PDB has 3 distinct residues (MET, LYS, LEU)
        assert out["sequence_length"] == 3

    def test_stub_mode_missing_pdb_raises(self, run_ctx, tmp_path: Path):
        stage = FoldStage()
        cfg = _stage_cfg("fold", "esmfold", {"mode": "stub"})
        with pytest.raises(FileNotFoundError):
            stage.run({"pdb_path": str(tmp_path / "missing.pdb")}, cfg, run_ctx)

    def test_validate_stub_requires_pdb_path(self):
        stage = FoldStage()
        cfg = _stage_cfg("fold", "esmfold", {"mode": "stub"})
        with pytest.raises(ValueError, match="pdb_path"):
            stage.validate_inputs({}, cfg)

    def test_validate_api_requires_sequence(self):
        stage = FoldStage()
        cfg = _stage_cfg("fold", "esmfold", {"mode": "api"})
        with pytest.raises(ValueError, match="sequence"):
            stage.validate_inputs({}, cfg)

    def test_invalid_mode_raises(self, receptor_pdb: Path, run_ctx):
        stage = FoldStage()
        cfg = _stage_cfg("fold", "esmfold", {"mode": "invalid_mode"})
        with pytest.raises(ValueError, match="Unknown FoldStage mode"):
            stage.run({"pdb_path": str(receptor_pdb)}, cfg, run_ctx)


# ---------------------------------------------------------------------------
# VinaDockStage (mock mode via FOLDCHAIN_MOCK_DOCK env var)
# ---------------------------------------------------------------------------

class TestVinaDockStage:
    def test_mock_returns_expected_keys(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = VinaDockStage()
        cfg = _stage_cfg("dock", "vina", {"mock": True, "num_poses": 3})
        out = stage.run(
            {"receptor": str(receptor_pdb), "ligands": str(ligands_sdf)}, cfg, run_ctx
        )
        assert "poses_sdf" in out
        assert "scores_csv" in out
        assert "best_score" in out
        assert isinstance(out["best_score"], float)
        assert out["best_score"] < 0  # docking scores are negative

    def test_mock_poses_sdf_written(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = VinaDockStage()
        cfg = _stage_cfg("dock", "vina", {"mock": True})
        out = stage.run(
            {"receptor": str(receptor_pdb), "ligands": str(ligands_sdf)}, cfg, run_ctx
        )
        poses = Path(out["poses_sdf"])
        assert poses.exists()
        assert "$$$$" in poses.read_text()

    def test_mock_scores_csv_has_header(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = VinaDockStage()
        cfg = _stage_cfg("dock", "vina", {"mock": True})
        out = stage.run(
            {"receptor": str(receptor_pdb), "ligands": str(ligands_sdf)}, cfg, run_ctx
        )
        with open(out["scores_csv"]) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) > 0
        assert "ligand_id" in rows[0]
        assert "score_kcal_mol" in rows[0]

    def test_validate_requires_receptor_and_ligands(self):
        stage = VinaDockStage()
        cfg = _stage_cfg("dock", "vina")
        with pytest.raises(ValueError, match="missing required inputs"):
            stage.validate_inputs({}, cfg)


# ---------------------------------------------------------------------------
# DiffDockStage (mock)
# ---------------------------------------------------------------------------

class TestDiffDockStage:
    def test_mock_run(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = DiffDockStage()
        cfg = _stage_cfg("dock_dd", "diffdock", {"mock": True})
        out = stage.run(
            {"receptor": str(receptor_pdb), "ligands": str(ligands_sdf)}, cfg, run_ctx
        )
        assert "poses_sdf" in out
        assert "scores_csv" in out
        assert out.get("mock") is True


# ---------------------------------------------------------------------------
# GninaRescoreStage (mock)
# ---------------------------------------------------------------------------

class TestGninaRescoreStage:
    def test_mock_run_rescores_poses(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = GninaRescoreStage()
        cfg = _stage_cfg("rescore", "gnina", {"mock": True})
        out = stage.run(
            {"receptor": str(receptor_pdb), "poses": str(ligands_sdf)}, cfg, run_ctx
        )
        assert "rescored_sdf" in out
        assert "scores_csv" in out
        assert "best_score" in out

    def test_mock_csv_has_gnina_columns(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = GninaRescoreStage()
        cfg = _stage_cfg("rescore", "gnina", {"mock": True})
        out = stage.run(
            {"receptor": str(receptor_pdb), "poses": str(ligands_sdf)}, cfg, run_ctx
        )
        with open(out["scores_csv"]) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert "gnina_score" in rows[0]
        assert "cnn_affinity" in rows[0]

    def test_rescored_sdf_has_gnina_tag(self, receptor_pdb: Path, ligands_sdf: Path, run_ctx):
        stage = GninaRescoreStage()
        cfg = _stage_cfg("rescore", "gnina", {"mock": True})
        out = stage.run(
            {"receptor": str(receptor_pdb), "poses": str(ligands_sdf)}, cfg, run_ctx
        )
        sdf_text = Path(out["rescored_sdf"]).read_text()
        assert "GNINA_Score" in sdf_text


# ---------------------------------------------------------------------------
# RankStage
# ---------------------------------------------------------------------------

class TestRankStage:
    def test_rank_produces_csv(self, scores_csv: Path, run_ctx):
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker", {"top_n": 5, "output_format": "csv"})
        out = stage.run({"scores": str(scores_csv)}, cfg, run_ctx)
        assert "ranked_csv" in out
        assert Path(out["ranked_csv"]).exists()

    def test_rank_top_n_respected(self, scores_csv: Path, run_ctx):
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker", {"top_n": 1, "output_format": "csv"})
        out = stage.run({"scores": str(scores_csv)}, cfg, run_ctx)
        assert len(out["top_ligands"]) == 1

    def test_rank_sorted_ascending(self, scores_csv: Path, run_ctx):
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker", {"top_n": 10, "output_format": "csv"})
        out = stage.run({"scores": str(scores_csv)}, cfg, run_ctx)
        assert out["best_score"] == pytest.approx(-9.2, abs=0.01)

    def test_rank_summary_json_written(self, scores_csv: Path, run_ctx):
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker", {"output_format": "csv"})
        out = stage.run({"scores": str(scores_csv)}, cfg, run_ctx)
        summary_path = Path(out["summary_json"])
        assert summary_path.exists()
        import json
        summary = json.loads(summary_path.read_text())
        assert isinstance(summary, list)
        assert summary[0]["rank"] == 1

    def test_rank_parquet_output(self, scores_csv: Path, run_ctx):
        pytest.importorskip("pyarrow")
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker", {"output_format": "parquet"})
        out = stage.run({"scores": str(scores_csv)}, cfg, run_ctx)
        assert "ranked_parquet" in out
        assert Path(out["ranked_parquet"]).exists()

    def test_rank_missing_scores_file_raises(self, run_ctx, tmp_path: Path):
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker")
        with pytest.raises(FileNotFoundError):
            stage.run({"scores": str(tmp_path / "missing.csv")}, cfg, run_ctx)

    def test_rank_no_recognisable_score_col_raises(self, run_ctx, tmp_path: Path):
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("ligand_id,pose,unknown_col\nA,1,foo\n")
        stage = RankStage()
        cfg = _stage_cfg("rank", "ranker")
        with pytest.raises((ValueError, Exception)):
            stage.run({"scores": str(bad_csv)}, cfg, run_ctx)

"""
RescoreStage: rescore docked poses with a more accurate scoring function.

Backends:
  gnina       – GNINA CNN scoring (GPU-preferred, CPU-compatible). Docker or local.
  vina_rescore – Re-score with Vina's own force field (fast, CPU).

Inputs:
  receptor  – path to receptor PDB
  poses     – path to docked poses SDF

Outputs:
  rescored_sdf  – SDF with updated score annotations
  scores_csv    – CSV: ligand_id, pose, vina_score, gnina_score (if available)
  best_score    – float, best rescored score
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..core.containers import run_in_container
from ..core.registry import register_stage
from ..core.stage import BaseStage, RunContext
from ..schemas import StageConfig

logger = logging.getLogger("foldchain.stages.rescore")

GNINA_IMAGE = "foldchain/gnina:latest"


# ---------------------------------------------------------------------------
# GNINA rescoring
# ---------------------------------------------------------------------------

@register_stage
class GninaRescoreStage(BaseStage):
    """GNINA CNN-based rescoring of docked poses."""

    name = "gnina"
    version = "1.0.0"
    description = "GNINA CNN-based rescoring"
    required_inputs = ["receptor", "poses"]
    default_params: dict[str, Any] = {
        "cnn_scoring": "rescore",  # rescore | refinement
        "num_mc_steps": 0,         # 0 = rescore only, no MC
        "mock": False,
    }
    default_image = GNINA_IMAGE

    def run(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        params = self.merged_params(config)

        if params.get("mock") or os.environ.get("FOLDCHAIN_MOCK_RESCORE", "").lower() in ("1", "true"):
            return self._mock_run(inputs, params, config, ctx)

        receptor_pdb = Path(str(inputs["receptor"]))
        poses_sdf = Path(str(inputs["poses"]))

        if not receptor_pdb.exists():
            raise FileNotFoundError(f"RescoreStage: receptor not found: {receptor_pdb}")
        if not poses_sdf.exists():
            raise FileNotFoundError(f"RescoreStage: poses SDF not found: {poses_sdf}")

        out_sdf = ctx.work_dir / "rescored_poses.sdf"

        device = "cuda" if config.gpu else "cpu"
        logger.info("GninaRescoreStage: device=%s, cnn_scoring=%s.", device, params["cnn_scoring"])

        shutil.copy(str(receptor_pdb), str(ctx.work_dir / "receptor.pdb"))
        shutil.copy(str(poses_sdf), str(ctx.work_dir / "poses.sdf"))

        gnina_args = [
            "--receptor", "/work/receptor.pdb",
            "--ligand", "/work/poses.sdf",
            "--out", "/work/rescored_poses.sdf",
            "--cnn_scoring", params["cnn_scoring"],
            "--num_mc_steps", str(params["num_mc_steps"]),
            "--no_gpu" if not config.gpu else "",
        ]
        gnina_args = [a for a in gnina_args if a]

        run_in_container(
            GNINA_IMAGE,
            ["gnina"] + gnina_args,
            volumes={str(ctx.work_dir): {"bind": "/work", "mode": "rw"}},
            gpu=config.gpu,
            fallback_binary="gnina",
            fallback_args=gnina_args,
            timeout=config.timeout,
        )

        scores_csv, best = _parse_gnina_sdf(out_sdf, ctx.work_dir / "rescore_scores.csv")

        return {
            "rescored_sdf": str(out_sdf),
            "scores_csv": str(scores_csv),
            "best_score": best,
        }

    def _mock_run(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        import random

        poses_sdf = Path(str(inputs.get("poses", "")))
        rows = []
        rng = random.Random(99)

        if poses_sdf.exists():
            text = poses_sdf.read_text(errors="replace")
            blocks = [b.strip() for b in text.split("$$$$") if b.strip()]
        else:
            blocks = [f"mock_lig_pose{i}" for i in range(3)]

        rescored_blocks = []
        for i, block in enumerate(blocks):
            name = block.splitlines()[0].strip() if block.splitlines() else f"pose_{i+1}"
            delta = rng.uniform(-1.5, 0.5)
            # Parse original score from SDF tag if present
            orig = _extract_sdf_score(block, "Docking_Score") or -7.0
            gnina_score = round(orig + delta, 3)
            cnn_affinity = round(abs(gnina_score) * 0.1 + rng.uniform(0, 0.2), 3)

            updated = _update_sdf_tag(block, "GNINA_Score", gnina_score)
            updated = _update_sdf_tag(updated, "CNN_Affinity", cnn_affinity)
            rescored_blocks.append(updated)

            lig_id = "_".join(name.split("_")[:-1]) if "_pose" in name else name
            pose_n = name.split("_pose")[-1] if "_pose" in name else str(i + 1)
            rows.append({
                "ligand_id": lig_id,
                "pose": pose_n,
                "gnina_score": gnina_score,
                "cnn_affinity": cnn_affinity,
            })

        out_sdf = ctx.work_dir / "rescored_poses.sdf"
        out_sdf.write_text("\n$$$$\n".join(rescored_blocks) + "\n$$$$\n")

        scores_csv = ctx.work_dir / "rescore_scores.csv"
        with scores_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["ligand_id", "pose", "gnina_score", "cnn_affinity"])
            writer.writeheader()
            writer.writerows(rows)

        best = min((r["gnina_score"] for r in rows), default=float("nan"))
        logger.info("GninaRescoreStage (mock): %d poses rescored, best=%.2f.", len(rows), best)

        return {
            "rescored_sdf": str(out_sdf),
            "scores_csv": str(scores_csv),
            "best_score": best,
            "mock": True,
        }


# ---------------------------------------------------------------------------
# Vina re-scoring backend
# ---------------------------------------------------------------------------

@register_stage
class VinaRescoreStage(BaseStage):
    """Re-score docked poses with AutoDock Vina's scoring function (CPU, fast)."""

    name = "vina_rescore"
    version = "1.0.0"
    description = "Vina force-field rescoring (CPU)"
    required_inputs = ["receptor", "poses"]
    default_params: dict[str, Any] = {
        "mock": False,
    }

    def run(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        params = self.merged_params(config)

        if params.get("mock") or os.environ.get("FOLDCHAIN_MOCK_RESCORE", "").lower() in ("1", "true"):
            return GninaRescoreStage()._mock_run(inputs, params, config, ctx)

        receptor_pdb = Path(str(inputs["receptor"]))
        poses_sdf = Path(str(inputs["poses"]))

        # Vina rescoring: convert SDF->PDBQT, run vina --score_only
        from .dock import _pdb_to_pdbqt, _sdf_to_pdbqt, VINA_IMAGE

        receptor_pdbqt = _pdb_to_pdbqt(receptor_pdb, ctx.work_dir, "receptor")
        ligand_pdbqt = _sdf_to_pdbqt(poses_sdf, ctx.work_dir, "all_poses")

        out_log = ctx.work_dir / "vina_rescore.log"
        args = [
            "--receptor", str(receptor_pdbqt),
            "--ligand", str(ligand_pdbqt),
            "--score_only",
        ]

        logs = run_in_container(
            VINA_IMAGE,
            ["vina"] + args,
            volumes={str(ctx.work_dir): {"bind": "/work", "mode": "rw"}},
            fallback_binary="vina",
            fallback_args=args,
            timeout=config.timeout,
        )
        out_log.write_text(logs)

        # Parse scores from vina output
        rows = _parse_vina_score_only(logs, poses_sdf)
        scores_csv = ctx.work_dir / "vina_rescore_scores.csv"
        with scores_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["ligand_id", "pose", "score_kcal_mol"])
            writer.writeheader()
            writer.writerows(rows)

        best = min((r["score_kcal_mol"] for r in rows), default=float("nan"))

        return {
            "rescored_sdf": str(poses_sdf),  # same poses, just re-scored
            "scores_csv": str(scores_csv),
            "best_score": best,
        }


# ---------------------------------------------------------------------------
# Parsing utilities
# ---------------------------------------------------------------------------

def _parse_gnina_sdf(sdf_path: Path, csv_path: Path) -> tuple[Path, float]:
    """Extract GNINA scores from SDF tags and write CSV."""
    rows: list[dict] = []
    if sdf_path.exists():
        text = sdf_path.read_text(errors="replace")
        for i, block in enumerate(text.split("$$$$")):
            if not block.strip():
                continue
            name = block.splitlines()[0].strip() if block.splitlines() else f"pose_{i}"
            gnina = _extract_sdf_score(block, "GNINA_Score") or _extract_sdf_score(block, "minimizedAffinity")
            cnn = _extract_sdf_score(block, "CNN_Affinity")
            rows.append({
                "ligand_id": name,
                "pose": i + 1,
                "gnina_score": gnina or 0.0,
                "cnn_affinity": cnn or 0.0,
            })

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ligand_id", "pose", "gnina_score", "cnn_affinity"])
        writer.writeheader()
        writer.writerows(rows)

    best = min((r["gnina_score"] for r in rows), default=float("nan"))
    return csv_path, best


def _parse_vina_score_only(logs: str, sdf_path: Path) -> list[dict]:
    rows = []
    for i, line in enumerate(logs.splitlines()):
        if "Affinity:" in line:
            try:
                score = float(line.split("Affinity:")[1].split()[0])
                rows.append({"ligand_id": f"pose_{i+1}", "pose": i + 1, "score_kcal_mol": score})
            except Exception:
                pass
    return rows


def _extract_sdf_score(block: str, tag: str) -> float | None:
    lines = block.splitlines()
    for j, line in enumerate(lines):
        if f"> <{tag}>" in line or f"<{tag}>" in line:
            if j + 1 < len(lines):
                try:
                    return float(lines[j + 1].strip())
                except ValueError:
                    pass
    return None


def _update_sdf_tag(block: str, tag: str, value: float) -> str:
    lines = block.splitlines()
    tag_line = f"> <{tag}>"
    for j, line in enumerate(lines):
        if tag_line in line:
            if j + 1 < len(lines):
                lines[j + 1] = f"{value:.4f}"
                return "\n".join(lines)
    # tag not present — append it before last line
    return block.rstrip() + f"\n> <{tag}>\n{value:.4f}\n"

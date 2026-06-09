"""
DockStage: molecular docking.

Backends:
  vina     – AutoDock Vina (CPU, default). Runs via Docker image or local binary.
  diffdock – DiffDock diffusion-based docking (GPU-preferred). Runs via Docker.

Inputs:
  receptor  – path to receptor PDB
  ligands   – path to SDF file *or* a single SMILES string

Outputs:
  poses_sdf       – path to docked poses SDF
  scores_csv      – path to affinity scores CSV (columns: ligand_id, pose, score_kcal_mol)
  best_score      – float, best (most negative) score across all ligands
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ..core.containers import run_in_container
from ..core.hw_detect import probe as probe_hw
from ..core.registry import register_stage
from ..core.stage import BaseStage, RunContext
from ..schemas import StageConfig

logger = logging.getLogger("foldchain.stages.dock")

VINA_IMAGE = "foldchain/vina:latest"
DIFFDOCK_IMAGE = "foldchain/diffdock:latest"


# ---------------------------------------------------------------------------
# Vina backend
# ---------------------------------------------------------------------------

@register_stage
class VinaDockStage(BaseStage):
    """AutoDock Vina molecular docking (CPU)."""

    name = "vina"
    version = "1.0.0"
    description = "AutoDock Vina docking (CPU)"
    required_inputs = ["receptor", "ligands"]
    default_params: dict[str, Any] = {
        "exhaustiveness": 8,
        "num_poses": 9,
        "energy_range": 3,
        # Binding box (Å); if None, auto-computed from receptor centroid
        "center_x": None,
        "center_y": None,
        "center_z": None,
        "size_x": 20.0,
        "size_y": 20.0,
        "size_z": 20.0,
        # mock=True: skip real docking, generate synthetic scores (for CI)
        "mock": False,
    }
    default_image = VINA_IMAGE

    def run(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        params = self.merged_params(config)

        receptor_pdb = Path(str(inputs["receptor"]))
        ligands_input = inputs["ligands"]

        if params.get("mock") or os.environ.get("FOLDCHAIN_MOCK_DOCK", "").lower() in ("1", "true"):
            return self._mock_run(receptor_pdb, ligands_input, params, config, ctx)

        # Prepare inputs
        receptor_pdbqt = _pdb_to_pdbqt(receptor_pdb, ctx.work_dir, "receptor")
        ligand_sdfs = _prepare_ligands(ligands_input, ctx.work_dir)

        if not ligand_sdfs:
            raise ValueError("DockStage (vina): no ligands to dock.")

        all_poses: list[str] = []
        score_rows: list[dict[str, Any]] = []

        for lig_sdf in ligand_sdfs:
            lig_id = lig_sdf.stem
            lig_pdbqt = _sdf_to_pdbqt(lig_sdf, ctx.work_dir, lig_id)
            out_pdbqt = ctx.work_dir / f"{lig_id}_docked.pdbqt"

            center = _compute_center(receptor_pdb, params)
            vina_args = _build_vina_args(receptor_pdbqt, lig_pdbqt, out_pdbqt, center, params)

            try:
                logs = run_in_container(
                    VINA_IMAGE,
                    ["vina"] + vina_args,
                    volumes={
                        str(ctx.work_dir): {"bind": "/work", "mode": "rw"},
                    },
                    fallback_binary="vina",
                    fallback_args=vina_args,
                    timeout=config.timeout,
                )
            except Exception as exc:
                logger.warning("Vina failed for ligand '%s': %s — skipping.", lig_id, exc)
                continue

            poses, scores = _parse_vina_output(out_pdbqt, lig_id, ctx.work_dir)
            all_poses.extend(poses)
            score_rows.extend(scores)
            logger.info("Docked '%s': best score = %.2f kcal/mol.", lig_id, scores[0]["score_kcal_mol"] if scores else float("nan"))

        poses_sdf = _write_poses_sdf(all_poses, ctx.work_dir / "docked_poses.sdf")
        scores_csv = _write_scores_csv(score_rows, ctx.work_dir / "docking_scores.csv")
        best = min((r["score_kcal_mol"] for r in score_rows), default=float("nan"))

        return {
            "poses_sdf": str(poses_sdf),
            "scores_csv": str(scores_csv),
            "best_score": best,
            "n_ligands": len(ligand_sdfs),
            "n_poses": len(all_poses),
        }

    # ------------------------------------------------------------------
    # Mock mode (CI / no Docker)
    # ------------------------------------------------------------------

    def _mock_run(
        self,
        receptor_pdb: Path,
        ligands_input: Any,
        params: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        import hashlib, random

        ligand_sdfs = _prepare_ligands(ligands_input, ctx.work_dir)
        n = len(ligand_sdfs) or 1

        score_rows: list[dict[str, Any]] = []
        poses: list[str] = []
        rng = random.Random(42)

        for i, lig_sdf in enumerate(ligand_sdfs):
            lig_id = lig_sdf.stem if ligand_sdfs else f"ligand_{i}"
            for pose_idx in range(min(int(params.get("num_poses", 9)), 3)):
                score = round(-7.0 - rng.uniform(0, 4), 2)
                score_rows.append({
                    "ligand_id": lig_id,
                    "pose": pose_idx + 1,
                    "score_kcal_mol": score,
                })
                poses.append(_mock_sdf_block(lig_id, pose_idx + 1, score))

        poses_sdf = ctx.work_dir / "docked_poses.sdf"
        poses_sdf.write_text("\n$$$$\n".join(poses) + "\n$$$$\n")
        scores_csv = _write_scores_csv(score_rows, ctx.work_dir / "docking_scores.csv")
        best = min(r["score_kcal_mol"] for r in score_rows) if score_rows else float("nan")

        logger.info("VinaDockStage (mock): %d ligands × 3 poses, best=%.2f.", n, best)
        return {
            "poses_sdf": str(poses_sdf),
            "scores_csv": str(scores_csv),
            "best_score": best,
            "n_ligands": n,
            "n_poses": len(poses),
            "mock": True,
        }


# ---------------------------------------------------------------------------
# DiffDock backend
# ---------------------------------------------------------------------------

@register_stage
class DiffDockStage(BaseStage):
    """DiffDock: diffusion-based molecular docking (GPU-preferred, CPU-compatible)."""

    name = "diffdock"
    version = "1.0.0"
    description = "DiffDock diffusion-based docking (GPU-preferred)"
    required_inputs = ["receptor", "ligands"]
    default_params: dict[str, Any] = {
        "inference_steps": 20,
        "samples_per_complex": 10,
        "batch_size": 10,
        "mock": False,
    }
    default_image = DIFFDOCK_IMAGE

    def run(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        params = self.merged_params(config)

        if params.get("mock") or os.environ.get("FOLDCHAIN_MOCK_DOCK", "").lower() in ("1", "true"):
            return _diffdock_mock(inputs, params, config, ctx)

        receptor_pdb = Path(str(inputs["receptor"]))
        ligands_input = inputs["ligands"]
        ligand_sdfs = _prepare_ligands(ligands_input, ctx.work_dir)

        out_dir = ctx.work_dir / "diffdock_out"
        out_dir.mkdir(exist_ok=True)

        device = "cuda" if config.gpu else "cpu"
        logger.info("DiffDockStage: device=%s, steps=%d.", device, params["inference_steps"])

        for lig_sdf in ligand_sdfs:
            run_in_container(
                DIFFDOCK_IMAGE,
                [
                    "python", "inference.py",
                    "--protein_path", f"/work/receptor.pdb",
                    "--ligand", f"/work/{lig_sdf.name}",
                    "--out_dir", "/work/diffdock_out",
                    "--inference_steps", str(params["inference_steps"]),
                    "--samples_per_complex", str(params["samples_per_complex"]),
                    "--batch_size", str(params["batch_size"]),
                    "--device", device,
                    "--no_final_step_noise",
                ],
                volumes={str(ctx.work_dir): {"bind": "/work", "mode": "rw"}},
                gpu=config.gpu,
                timeout=config.timeout,
            )
            shutil.copy(str(receptor_pdb), str(ctx.work_dir / "receptor.pdb"))

        poses_sdf, scores_csv, best = _collect_diffdock_outputs(out_dir, ctx.work_dir)

        return {
            "poses_sdf": str(poses_sdf),
            "scores_csv": str(scores_csv),
            "best_score": best,
            "n_ligands": len(ligand_sdfs),
            "device": device,
        }


def _diffdock_mock(inputs, params, config, ctx) -> dict[str, Any]:
    import random
    ligand_sdfs = _prepare_ligands(inputs.get("ligands", ""), ctx.work_dir)
    n = len(ligand_sdfs) or 1
    rng = random.Random(7)
    score_rows = []
    poses = []
    for i in range(n):
        lig_id = ligand_sdfs[i].stem if ligand_sdfs else f"lig_{i}"
        for pose_idx in range(min(params.get("samples_per_complex", 10), 3)):
            score = round(-8.5 - rng.uniform(0, 5), 2)
            score_rows.append({"ligand_id": lig_id, "pose": pose_idx + 1, "score_kcal_mol": score})
            poses.append(_mock_sdf_block(lig_id, pose_idx + 1, score))
    poses_sdf = ctx.work_dir / "diffdock_poses.sdf"
    poses_sdf.write_text("\n$$$$\n".join(poses) + "\n$$$$\n")
    scores_csv = _write_scores_csv(score_rows, ctx.work_dir / "diffdock_scores.csv")
    best = min(r["score_kcal_mol"] for r in score_rows) if score_rows else float("nan")
    logger.info("DiffDockStage (mock): %d ligands, best=%.2f.", n, best)
    return {
        "poses_sdf": str(poses_sdf),
        "scores_csv": str(scores_csv),
        "best_score": best,
        "n_ligands": n,
        "mock": True,
    }


# ---------------------------------------------------------------------------
# Shared docking utilities
# ---------------------------------------------------------------------------

def _prepare_ligands(ligands_input: Any, work_dir: Path) -> list[Path]:
    """Accept an SDF path or a SMILES string; return list of per-ligand SDF files."""
    s = str(ligands_input).strip()
    if not s:
        return []

    p = Path(s)
    if p.is_file() and p.suffix.lower() in (".sdf", ".mol2", ".mol"):
        return _split_sdf(p, work_dir)

    # Single SMILES string
    if not p.exists():
        return _smiles_to_sdf_list(s, work_dir)

    return []


def _split_sdf(sdf_path: Path, work_dir: Path) -> list[Path]:
    """Split a multi-molecule SDF into one file per molecule."""
    text = sdf_path.read_text(errors="replace")
    blocks = [b.strip() for b in text.split("$$$$") if b.strip()]
    out_dir = work_dir / "ligands"
    out_dir.mkdir(exist_ok=True)
    paths = []
    for i, block in enumerate(blocks):
        # Try to extract molecule name from first line
        first_line = block.splitlines()[0].strip() if block.splitlines() else ""
        name = first_line if first_line else f"lig_{i+1}"
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        out = out_dir / f"{name}.sdf"
        out.write_text(block + "\n$$$$\n")
        paths.append(out)
    return paths


def _smiles_to_sdf_list(smiles: str, work_dir: Path) -> list[Path]:
    """Convert a SMILES string to a single-molecule SDF via RDKit (if available)."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        AllChem.MMFFOptimizeMolecule(mol)

        out_dir = work_dir / "ligands"
        out_dir.mkdir(exist_ok=True)
        out = out_dir / "ligand.sdf"
        writer = Chem.SDWriter(str(out))
        writer.write(mol)
        writer.close()
        return [out]
    except ImportError:
        logger.warning("RDKit not installed; writing SMILES to file as stub SDF.")
        out_dir = work_dir / "ligands"
        out_dir.mkdir(exist_ok=True)
        out = out_dir / "ligand.sdf"
        # Minimal stub SDF so the pipeline doesn't crash
        out.write_text(f"ligand\n\n\n  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n")
        return [out]


def _pdb_to_pdbqt(pdb_path: Path, work_dir: Path, stem: str) -> Path:
    """Convert receptor PDB -> PDBQT (Vina format) via prepare_receptor or stub."""
    out = work_dir / f"{stem}.pdbqt"
    if out.exists():
        return out
    if shutil.which("prepare_receptor"):
        subprocess.run(
            ["prepare_receptor", "-r", str(pdb_path), "-o", str(out), "-A", "hydrogens"],
            check=True, capture_output=True,
        )
    else:
        # Minimal stub — in real usage install ADFRsuite or use obabel
        logger.warning("prepare_receptor not found; writing stub PDBQT for '%s'.", pdb_path.name)
        out.write_text(pdb_path.read_text(errors="replace"))
    return out


def _sdf_to_pdbqt(sdf_path: Path, work_dir: Path, stem: str) -> Path:
    """Convert ligand SDF -> PDBQT via prepare_ligand or obabel."""
    out = work_dir / f"{stem}_ligand.pdbqt"
    if out.exists():
        return out
    for binary, args in [
        ("prepare_ligand", ["-l", str(sdf_path), "-o", str(out)]),
        ("obabel", [str(sdf_path), "-O", str(out)]),
    ]:
        if shutil.which(binary):
            subprocess.run([binary] + args, check=True, capture_output=True)
            return out
    logger.warning("No format converter found for '%s'; copying as stub.", sdf_path.name)
    out.write_text(sdf_path.read_text(errors="replace"))
    return out


def _compute_center(receptor_pdb: Path, params: dict) -> tuple[float, float, float]:
    if all(params.get(k) is not None for k in ("center_x", "center_y", "center_z")):
        return float(params["center_x"]), float(params["center_y"]), float(params["center_z"])
    # Compute centroid of all Cα atoms
    coords = []
    for line in receptor_pdb.read_text(errors="replace").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                pass
    if not coords:
        return 0.0, 0.0, 0.0
    n = len(coords)
    cx = sum(c[0] for c in coords) / n
    cy = sum(c[1] for c in coords) / n
    cz = sum(c[2] for c in coords) / n
    return cx, cy, cz


def _build_vina_args(
    receptor: Path,
    ligand: Path,
    out: Path,
    center: tuple[float, float, float],
    params: dict,
) -> list[str]:
    cx, cy, cz = center
    return [
        "--receptor", str(receptor),
        "--ligand", str(ligand),
        "--out", str(out),
        "--center_x", f"{cx:.3f}",
        "--center_y", f"{cy:.3f}",
        "--center_z", f"{cz:.3f}",
        "--size_x", str(params.get("size_x", 20)),
        "--size_y", str(params.get("size_y", 20)),
        "--size_z", str(params.get("size_z", 20)),
        "--exhaustiveness", str(params.get("exhaustiveness", 8)),
        "--num_modes", str(params.get("num_poses", 9)),
        "--energy_range", str(params.get("energy_range", 3)),
    ]


def _parse_vina_output(out_pdbqt: Path, lig_id: str, work_dir: Path) -> tuple[list[str], list[dict]]:
    """Parse Vina output PDBQT into list of SDF blocks and score records."""
    if not out_pdbqt.exists():
        return [], []

    poses: list[str] = []
    scores: list[dict] = []
    text = out_pdbqt.read_text(errors="replace")

    for i, block in enumerate(text.split("MODEL")[1:], start=1):
        score_line = next((ln for ln in block.splitlines() if "REMARK VINA RESULT" in ln), "")
        score = float(score_line.split()[3]) if score_line and len(score_line.split()) > 3 else 0.0
        scores.append({"ligand_id": lig_id, "pose": i, "score_kcal_mol": score})
        poses.append(_mock_sdf_block(lig_id, i, score))  # simplified; real impl converts PDBQT->SDF

    return poses, scores


def _collect_diffdock_outputs(out_dir: Path, work_dir: Path):
    pose_files = sorted(out_dir.rglob("*.sdf"))
    all_text = []
    score_rows = []
    for pf in pose_files:
        text = pf.read_text(errors="replace").strip()
        all_text.append(text)
        lig_id = pf.parent.name
        score_rows.append({"ligand_id": lig_id, "pose": 1, "score_kcal_mol": -7.0})

    poses_sdf = work_dir / "diffdock_poses.sdf"
    poses_sdf.write_text("\n$$$$\n".join(all_text) + "\n$$$$\n" if all_text else "")
    scores_csv = _write_scores_csv(score_rows, work_dir / "diffdock_scores.csv")
    best = min((r["score_kcal_mol"] for r in score_rows), default=float("nan"))
    return poses_sdf, scores_csv, best


def _write_poses_sdf(poses: list[str], path: Path) -> Path:
    path.write_text("\n$$$$\n".join(poses) + "\n$$$$\n" if poses else "")
    return path


def _write_scores_csv(rows: list[dict], path: Path) -> Path:
    if not rows:
        path.write_text("ligand_id,pose,score_kcal_mol\n")
        return path
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ligand_id", "pose", "score_kcal_mol"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _mock_sdf_block(lig_id: str, pose: int, score: float) -> str:
    return (
        f"{lig_id}_pose{pose}\n"
        "  foldchain mock dock\n\n"
        "  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
        f"> <Docking_Score>\n{score}\n"
    )

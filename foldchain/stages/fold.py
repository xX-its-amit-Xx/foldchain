"""
FoldStage: protein structure prediction via ESMFold.

Modes (selected by params.mode):
  stub   – accept a pre-computed PDB file passed in inputs.pdb_path (default)
  api    – call the HuggingFace ESMFold inference API
  local  – run facebook/esmfold_v1 locally via transformers (requires GPU extra)

GPU behaviour:
  - mode=local with gpu=False runs on CPU (slow but functional).
  - mode=local with gpu=True requires CUDA; auto-downgraded by the DAG if absent.
  - modes stub/api are always CPU-safe.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from ..core.registry import register_stage
from ..core.stage import BaseStage, RunContext
from ..schemas import StageConfig

logger = logging.getLogger("foldchain.stages.fold")

_HF_ESMFOLD_API = "https://api-inference.huggingface.co/models/facebook/esmfold_v1"


@register_stage
class FoldStage(BaseStage):
    """Predict a 3-D structure from an amino-acid sequence using ESMFold."""

    name = "esmfold"
    version = "1.0.0"
    description = "Protein structure prediction (ESMFold)"
    default_params: dict[str, Any] = {
        "mode": "stub",   # stub | api | local
        "chunk_size": 64,
    }

    def run(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        params = self.merged_params(config)
        mode = params.get("mode", "stub")

        ctx.log(f"FoldStage mode={mode}")

        if mode == "stub":
            return self._run_stub(inputs, config, ctx)
        if mode == "api":
            return self._run_api(inputs, params, config, ctx)
        if mode == "local":
            return self._run_local(inputs, params, config, ctx)

        raise ValueError(
            f"Unknown FoldStage mode '{mode}'. Valid options: stub, api, local."
        )

    def validate_inputs(self, inputs: dict[str, Any], config: StageConfig) -> None:
        params = self.merged_params(config)
        mode = params.get("mode", "stub")
        if mode == "stub":
            if "pdb_path" not in inputs:
                raise ValueError(
                    "FoldStage (mode=stub) requires inputs.pdb_path pointing to an existing PDB file."
                )
        else:
            if "sequence" not in inputs:
                raise ValueError(
                    f"FoldStage (mode={mode}) requires inputs.sequence (amino-acid string)."
                )

    # ------------------------------------------------------------------
    # Mode: stub
    # ------------------------------------------------------------------

    def _run_stub(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        src = Path(str(inputs["pdb_path"]))
        if not src.exists():
            raise FileNotFoundError(
                f"FoldStage (mode=stub): pdb_path does not exist: {src}"
            )

        dest = ctx.work_dir / f"{config.name}_structure.pdb"
        dest.write_bytes(src.read_bytes())

        # Count residues for metadata
        n_residues = _count_residues(dest)
        logger.info("FoldStage (stub): copied %s — %d residues.", src.name, n_residues)

        return {
            "structure_pdb": str(dest),
            "sequence_length": n_residues,
            "mode": "stub",
            "source_pdb": str(src),
        }

    # ------------------------------------------------------------------
    # Mode: api (HuggingFace inference endpoint)
    # ------------------------------------------------------------------

    def _run_api(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        import requests

        sequence = str(inputs["sequence"])
        hf_token = params.get("hf_token") or __import__("os").environ.get("HF_TOKEN", "")

        headers = {"Content-Type": "application/json"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

        logger.info("FoldStage (api): calling HuggingFace ESMFold for seq len=%d.", len(sequence))
        resp = requests.post(
            _HF_ESMFOLD_API,
            headers=headers,
            json={"inputs": sequence},
            timeout=300,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"ESMFold API returned HTTP {resp.status_code}: {resp.text[:500]}"
            )

        pdb_text = resp.text
        dest = ctx.work_dir / f"{config.name}_structure.pdb"
        dest.write_text(pdb_text)

        n_residues = _count_residues(dest)
        logger.info("FoldStage (api): wrote %s (%d residues).", dest.name, n_residues)

        return {
            "structure_pdb": str(dest),
            "sequence_length": n_residues,
            "mode": "api",
            "sequence": sequence,
        }

    # ------------------------------------------------------------------
    # Mode: local (facebook/esmfold_v1 via transformers)
    # ------------------------------------------------------------------

    def _run_local(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        try:
            import torch
            from transformers import AutoTokenizer, EsmForProteinFolding
        except ImportError as exc:
            raise ImportError(
                "FoldStage (mode=local) requires the 'gpu' extras: "
                "pip install 'foldchain[gpu]'"
            ) from exc

        sequence = str(inputs["sequence"])
        chunk_size = int(params.get("chunk_size", 64))

        device = "cuda" if (config.gpu and torch.cuda.is_available()) else "cpu"
        logger.info(
            "FoldStage (local): loading ESMFold on device=%s, chunk_size=%d.", device, chunk_size
        )

        tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
        model = model.to(device)
        model.trunk.set_chunk_size(chunk_size)

        with torch.no_grad():
            tokenized = tokenizer(
                [sequence], return_tensors="pt", add_special_tokens=False
            )
            tokenized = {k: v.to(device) for k, v in tokenized.items()}
            outputs = model(**tokenized)

        # Convert to PDB via transformers utility
        from transformers.models.esm.openfold_utils.protein import to_pdb, Protein
        from transformers.models.esm.openfold_utils.feats import atom14_to_atom37

        pdb_str = model.output_to_pdb(outputs)[0]
        dest = ctx.work_dir / f"{config.name}_structure.pdb"
        dest.write_text(pdb_str)

        n_residues = _count_residues(dest)
        logger.info("FoldStage (local): wrote %s (%d residues).", dest.name, n_residues)

        return {
            "structure_pdb": str(dest),
            "sequence_length": n_residues,
            "mode": "local",
            "device": device,
            "sequence": sequence,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_residues(pdb_path: Path) -> int:
    """Count unique (chain, residue_seq) pairs in a PDB ATOM section."""
    seen: set[tuple[str, str]] = set()
    try:
        for line in pdb_path.read_text(errors="replace").splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                chain = line[21]
                res_seq = line[22:26].strip()
                seen.add((chain, res_seq))
    except Exception:
        return 0
    return len(seen)

"""
RankStage: aggregate scores across poses/ligands and produce a ranked report.

Pure Python (no Docker, no GPU) — works entirely with pandas.

Inputs:
  scores  – path to CSV with at minimum columns: ligand_id, score_kcal_mol
            (or gnina_score, cnn_affinity — auto-detected)

Outputs:
  ranked_csv     – CSV: rank, ligand_id, best_score, mean_score, n_poses
  ranked_parquet – Parquet equivalent (optional, when output_format includes parquet)
  top_ligands    – list of top-N ligand_ids (JSON-serialisable)
  best_score     – float
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..core.registry import register_stage
from ..core.stage import BaseStage, RunContext
from ..schemas import StageConfig

logger = logging.getLogger("foldchain.stages.rank")


@register_stage
class RankStage(BaseStage):
    """Aggregate docking scores and rank ligands."""

    name = "ranker"
    version = "1.0.0"
    description = "Score aggregation and ligand ranking"
    required_inputs = ["scores"]
    default_params: dict[str, Any] = {
        "top_n": 10,
        "score_column": "auto",   # auto-detect, or specify: score_kcal_mol / gnina_score
        "aggregate": "min",       # min | mean | max (most negative = best docking score)
        "output_format": "csv",   # csv | parquet | both
        "ascending": True,        # True = most negative (best) first
    }

    def run(
        self,
        inputs: dict[str, Any],
        config: StageConfig,
        ctx: RunContext,
    ) -> dict[str, Any]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("RankStage requires pandas: pip install pandas") from exc

        params = self.merged_params(config)
        scores_path = Path(str(inputs["scores"]))

        if not scores_path.exists():
            raise FileNotFoundError(f"RankStage: scores file not found: {scores_path}")

        df = pd.read_csv(scores_path)
        logger.info("RankStage: loaded %d rows from %s.", len(df), scores_path.name)

        score_col = _detect_score_column(df, params["score_column"])
        logger.info("RankStage: using score column '%s'.", score_col)

        # Aggregate per-ligand
        agg_fn = params["aggregate"]
        grouped = df.groupby("ligand_id")[score_col].agg(
            best_score=agg_fn if agg_fn != "min" else "min",
            mean_score="mean",
            n_poses="count",
        ).reset_index()

        grouped = grouped.sort_values("best_score", ascending=params["ascending"])
        grouped.insert(0, "rank", range(1, len(grouped) + 1))

        top_n = int(params["top_n"])
        top = grouped.head(top_n)
        top_ligands = top["ligand_id"].tolist()

        logger.info(
            "RankStage: ranked %d ligands. Top 3: %s",
            len(grouped),
            ", ".join(f"{row.ligand_id} ({row.best_score:.2f})" for row in top.head(3).itertuples()),
        )

        # Write outputs
        output_format = params["output_format"]
        outputs: dict[str, Any] = {
            "top_ligands": top_ligands,
            "best_score": float(grouped["best_score"].iloc[0]) if len(grouped) else float("nan"),
            "n_ligands_ranked": len(grouped),
        }

        if output_format in ("csv", "both"):
            csv_path = ctx.work_dir / "ranked_ligands.csv"
            grouped.to_csv(csv_path, index=False, float_format="%.4f")
            outputs["ranked_csv"] = str(csv_path)
            logger.info("RankStage: wrote ranked CSV -> %s", csv_path)

        if output_format in ("parquet", "both"):
            try:
                import pyarrow  # noqa: F401
                parquet_path = ctx.work_dir / "ranked_ligands.parquet"
                grouped.to_parquet(parquet_path, index=False)
                outputs["ranked_parquet"] = str(parquet_path)
                logger.info("RankStage: wrote ranked Parquet -> %s", parquet_path)
            except ImportError:
                logger.warning("pyarrow not installed; skipping Parquet output.")

        # Always write top-N summary JSON
        summary_path = ctx.work_dir / "top_ligands.json"
        summary = top[["rank", "ligand_id", "best_score", "mean_score", "n_poses"]].to_dict(
            orient="records"
        )
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        outputs["summary_json"] = str(summary_path)

        return outputs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_KNOWN_SCORE_COLS = [
    "score_kcal_mol",
    "gnina_score",
    "cnn_affinity",
    "affinity",
    "score",
    "docking_score",
]


def _detect_score_column(df, hint: str) -> str:
    """Return the score column to use, auto-detecting if hint == 'auto'."""
    if hint != "auto" and hint in df.columns:
        return hint
    for col in _KNOWN_SCORE_COLS:
        if col in df.columns:
            return col
    # Fallback: first numeric column that isn't 'pose' or 'rank'
    for col in df.columns:
        if col not in ("pose", "rank", "ligand_id") and df[col].dtype.kind == "f":
            logger.warning("RankStage: auto-selected score column '%s'.", col)
            return col
    raise ValueError(
        f"RankStage: could not find a score column in CSV. "
        f"Available columns: {list(df.columns)}. "
        f"Known columns: {_KNOWN_SCORE_COLS}."
    )

"""
DAG executor: topological ordering, input resolution, caching, and run management.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..schemas import (
    PipelineConfig,
    RunManifest,
    StageConfig,
    StageResult,
    StorageConfig,
)
from .cache import CacheBackend
from .hw_detect import probe as probe_hw
from .registry import get_stage
from .stage import RunContext
from .storage import StorageBackend

logger = logging.getLogger("foldchain.dag")

# Matches {{stage_name.output_key}} template references
_REF_RE = re.compile(r"\{\{(\w+)\.(\w+)\}\}")


# ---------------------------------------------------------------------------
# Pipeline loading
# ---------------------------------------------------------------------------

def load_pipeline(path: str | Path) -> PipelineConfig:
    """Parse a YAML or JSON pipeline file and validate it with Pydantic."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pipeline file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(text)
    elif p.suffix == ".json":
        raw = json.loads(text)
    else:
        raise ValueError(f"Unsupported pipeline format: {p.suffix}. Use .yaml or .json.")
    try:
        return PipelineConfig.model_validate(raw)
    except Exception as exc:
        raise ValueError(f"Pipeline validation failed:\n{exc}") from exc


# ---------------------------------------------------------------------------
# DAG executor
# ---------------------------------------------------------------------------

class DAGExecutor:
    """
    Runs a validated PipelineConfig stage by stage in topological order.

    Responsibilities:
    - Topological sort (detects cycles).
    - ``{{stage.key}}`` reference resolution in inputs.
    - Per-stage caching (skip re-runs with identical inputs/params).
    - Structured JSON logging and RunManifest persistence.
    - GPU auto-downgrade: if a stage requests gpu=True but none is detected,
      it is silently demoted to cpu and a warning is emitted.
    """

    def __init__(
        self,
        pipeline: PipelineConfig,
        *,
        work_dir: Path | None = None,
        storage: StorageBackend | None = None,
        dry_run: bool = False,
        resume: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.dry_run = dry_run
        self.resume = resume

        # Work dir: per-run scratch space
        self.work_dir = Path(work_dir or pipeline.work_dir).expanduser().resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

        # Storage backend
        self.storage = storage or StorageBackend(pipeline.storage)
        self.cache = CacheBackend(self.storage)

        # Collected outputs per stage name, used for reference resolution
        self._outputs: dict[str, dict[str, Any]] = {}

        # Probe hardware once per run
        self.hw = probe_hw()

    # ------------------------------------------------------------------
    # Public: run a full pipeline
    # ------------------------------------------------------------------

    def run(self, run_id: str) -> RunManifest:
        manifest = RunManifest(
            run_id=run_id,
            pipeline_name=self.pipeline.name,
            pipeline_version=self.pipeline.version,
            status="running",
            work_dir=str(self.work_dir),
            storage_root=self.storage.config.root,
        )
        self._persist_manifest(manifest)

        ordered = self._topological_sort()
        logger.info(
            "Starting run '%s' — %d stage(s): %s",
            run_id,
            len(ordered),
            " -> ".join(s.name for s in ordered),
        )

        completed_names: set[str] = set()
        any_failed = False

        # Load prior outputs when resuming
        if self.resume:
            completed_names = self._load_prior_outputs(run_id, manifest)

        for stage_cfg in ordered:
            if stage_cfg.name in completed_names:
                logger.info("Skipping completed stage '%s' (resume).", stage_cfg.name)
                continue

            result = self._run_stage(stage_cfg, run_id, manifest)
            manifest.stages.append(result)
            self._persist_manifest(manifest)

            if result.status in ("success", "cached", "skipped"):
                self._outputs[stage_cfg.name] = result.outputs
            else:
                any_failed = True
                logger.error("Stage '%s' failed — aborting pipeline.", stage_cfg.name)
                break

        manifest.finished_at = datetime.now(timezone.utc)
        manifest.status = "failed" if any_failed else "success"
        self._persist_manifest(manifest)
        return manifest

    # ------------------------------------------------------------------
    # Public: validate only (no execution)
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Return a list of validation warnings (empty list = all OK)."""
        warnings: list[str] = []
        try:
            self._topological_sort()
        except ValueError as exc:
            warnings.append(str(exc))

        for stage in self.pipeline.stages:
            try:
                cls = get_stage(stage.tool)
            except KeyError as exc:
                warnings.append(str(exc))
                continue

            if stage.gpu and not self.hw.gpu_available:
                warnings.append(
                    f"Stage '{stage.name}': gpu=true requested but no GPU detected; "
                    "will run on CPU backend."
                )

            instance = cls()
            try:
                # Use empty inputs for structural validation only
                instance.validate_inputs(stage.inputs, stage)
            except ValueError as exc:
                # May fail due to missing {{refs}} — that's OK at validate time
                if "{{" not in str(exc):
                    warnings.append(f"Stage '{stage.name}': {exc}")

        return warnings

    # ------------------------------------------------------------------
    # Internal: single stage execution
    # ------------------------------------------------------------------

    def _run_stage(self, cfg: StageConfig, run_id: str, manifest: RunManifest) -> StageResult:
        result = StageResult(
            stage_name=cfg.name,
            tool=cfg.tool,
            status="running",
            started_at=datetime.now(timezone.utc),
        )
        logger.info("Starting stage '%s' (tool=%s).", cfg.name, cfg.tool)

        # GPU auto-downgrade
        effective_gpu = cfg.gpu
        if cfg.gpu and not self.hw.gpu_available:
            logger.warning(
                "Stage '%s': gpu=true but no GPU detected — falling back to CPU.",
                cfg.name,
            )
            effective_gpu = False

        try:
            cls = get_stage(cfg.tool)
            instance = cls()

            # Build effective config (may have gpu overridden)
            effective_cfg = cfg.model_copy(update={"gpu": effective_gpu})

            inputs = self._resolve_inputs(cfg)
            if not self.dry_run:
                instance.validate_inputs(inputs, effective_cfg)

            # Caching
            if cfg.cache:
                cache_key = instance.get_cache_key(inputs, effective_cfg)
                result.cache_key = cache_key
                cached = self.cache.lookup(cache_key)
                if cached is not None:
                    result.status = "cached"
                    result.outputs = cached
                    result.cache_hit = True
                    result.finished_at = datetime.now(timezone.utc)
                    result.duration_seconds = 0.0
                    logger.info("Stage '%s': cache hit (key=%s).", cfg.name, cache_key[:8])
                    return result

            if self.dry_run:
                result.status = "skipped"
                result.outputs = {"dry_run": True}
                result.finished_at = datetime.now(timezone.utc)
                logger.info("Stage '%s': dry-run skipped.", cfg.name)
                return result

            ctx = RunContext(
                run_id=run_id,
                work_dir=self.work_dir / cfg.name,
                storage=self.storage,
                hw_info=self.hw,
                dry_run=self.dry_run,
            )
            ctx.work_dir.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            outputs = instance.run(inputs, effective_cfg, ctx)
            elapsed = time.perf_counter() - t0

            result.status = "success"
            result.outputs = outputs
            result.finished_at = datetime.now(timezone.utc)
            result.duration_seconds = elapsed

            if cfg.cache and result.cache_key:
                self.cache.store(result.cache_key, outputs)

            logger.info(
                "Stage '%s' succeeded in %.1fs.", cfg.name, elapsed
            )

        except Exception as exc:
            result.status = "failed"
            result.error = str(exc)
            result.finished_at = datetime.now(timezone.utc)
            logger.exception("Stage '%s' raised an exception.", cfg.name)

        return result

    # ------------------------------------------------------------------
    # Internal: DAG helpers
    # ------------------------------------------------------------------

    def _topological_sort(self) -> list[StageConfig]:
        """Kahn's algorithm — returns stages in valid execution order."""
        stage_map = {s.name: s for s in self.pipeline.stages}
        in_degree: dict[str, int] = {s.name: 0 for s in self.pipeline.stages}

        for s in self.pipeline.stages:
            for dep in s.depends_on:
                in_degree[s.name] += 1

        queue = [s for s in self.pipeline.stages if in_degree[s.name] == 0]
        order: list[StageConfig] = []

        while queue:
            node = queue.pop(0)
            order.append(node)
            for s in self.pipeline.stages:
                if node.name in s.depends_on:
                    in_degree[s.name] -= 1
                    if in_degree[s.name] == 0:
                        queue.append(s)

        if len(order) != len(self.pipeline.stages):
            remaining = [s.name for s in self.pipeline.stages if s not in order]
            raise ValueError(
                f"Pipeline contains a cycle or unresolvable dependency among: {remaining}"
            )
        return order

    def _resolve_inputs(self, stage: StageConfig) -> dict[str, Any]:
        """Substitute all {{prev_stage.key}} references in stage.inputs."""
        resolved: dict[str, Any] = {}
        for k, v in stage.inputs.items():
            if isinstance(v, str) and "{{" in v:
                try:
                    resolved[k] = _resolve_string(v, self._outputs, stage.name)
                except ValueError:
                    if self.dry_run:
                        # In dry-run mode, leave unresolvable references as-is
                        resolved[k] = v
                    else:
                        raise
            else:
                resolved[k] = v
        return resolved

    def _persist_manifest(self, manifest: RunManifest) -> None:
        try:
            self.storage.save_manifest(manifest.run_id, manifest.model_dump(mode="json"))
        except Exception as exc:
            logger.warning("Could not persist manifest: %s", exc)

    def _load_prior_outputs(self, run_id: str, manifest: RunManifest) -> set[str]:
        """On resume, reload completed stage outputs from the stored manifest."""
        prior = self.storage.load_manifest(run_id)
        if not prior:
            return set()
        completed: set[str] = set()
        for stage_data in prior.get("stages", []):
            if stage_data.get("status") in ("success", "cached"):
                name = stage_data["stage_name"]
                self._outputs[name] = stage_data.get("outputs", {})
                manifest.stages.append(StageResult.model_validate(stage_data))
                completed.add(name)
        logger.info("Resumed run '%s': %d stage(s) already complete.", run_id, len(completed))
        return completed


# ---------------------------------------------------------------------------
# Reference resolution helper
# ---------------------------------------------------------------------------

def _resolve_string(
    template: str,
    outputs: dict[str, dict[str, Any]],
    stage_name: str,
) -> str:
    def _sub(match: re.Match) -> str:
        ref_stage, ref_key = match.group(1), match.group(2)
        if ref_stage not in outputs:
            raise ValueError(
                f"Stage '{stage_name}' references '{{{{ {ref_stage}.{ref_key} }}}}' "
                f"but stage '{ref_stage}' has not produced outputs yet."
            )
        stage_out = outputs[ref_stage]
        if ref_key not in stage_out:
            raise ValueError(
                f"Stage '{stage_name}' references '{{{{ {ref_stage}.{ref_key} }}}}' "
                f"but stage '{ref_stage}' did not output '{ref_key}'. "
                f"Available keys: {sorted(stage_out.keys())}"
            )
        return str(stage_out[ref_key])

    return _REF_RE.sub(_sub, template)

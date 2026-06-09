"""
Pydantic v2 schemas for foldchain pipeline configuration and results.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Storage configuration
# ---------------------------------------------------------------------------

class StorageConfig(BaseModel):
    """Storage backend for artifacts and cache."""

    backend: Literal["local", "s3"] = "local"
    root: str = "./foldchain_results"

    # S3 / MinIO settings (ignored when backend="local")
    endpoint_url: Optional[str] = None
    bucket: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None

    @field_validator("root")
    @classmethod
    def expand_root(cls, v: str) -> str:
        return str(Path(v).expanduser())


# ---------------------------------------------------------------------------
# Per-stage configuration
# ---------------------------------------------------------------------------

class ContainerConfig(BaseModel):
    """Override container settings for a stage."""

    image: Optional[str] = None
    # Extra Docker run flags: e.g. {"shm_size": "2g"}
    extra: dict[str, Any] = Field(default_factory=dict)


class StageConfig(BaseModel):
    """Configuration for one pipeline stage."""

    name: str = Field(..., description="Unique stage identifier used in DAG references.")
    tool: str = Field(..., description="Registered stage tool name (e.g. 'esmfold', 'vina').")
    depends_on: list[str] = Field(
        default_factory=list,
        description="Names of stages this stage depends on; drives execution order.",
    )
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Input values. Use {{stage.output_key}} to reference prior-stage outputs.",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Tool-specific parameters (e.g. exhaustiveness, num_poses).",
    )
    gpu: bool = Field(
        False,
        description="Request GPU execution. Overridden to False when no GPU is detected.",
    )
    cache: bool = Field(True, description="Enable result caching for this stage.")
    container: Optional[ContainerConfig] = None
    timeout: int = Field(3600, description="Stage timeout in seconds.")
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Extra environment variables passed into the container.",
    )


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------

class PipelineConfig(BaseModel):
    """Top-level pipeline definition loaded from YAML/JSON."""

    version: str = "1.0"
    name: str
    description: str = ""
    work_dir: str = "./foldchain_run"
    storage: StorageConfig = Field(default_factory=StorageConfig)
    stages: list[StageConfig]

    @field_validator("stages")
    @classmethod
    def unique_stage_names(cls, stages: list[StageConfig]) -> list[StageConfig]:
        names = [s.name for s in stages]
        seen: set[str] = set()
        for n in names:
            if n in seen:
                raise ValueError(
                    f"Duplicate stage name '{n}'. All stage names must be unique."
                )
            seen.add(n)
        return stages

    @model_validator(mode="after")
    def validate_dependencies(self) -> "PipelineConfig":
        stage_names = {s.name for s in self.stages}
        for stage in self.stages:
            for dep in stage.depends_on:
                if dep not in stage_names:
                    raise ValueError(
                        f"Stage '{stage.name}' depends on unknown stage '{dep}'. "
                        f"Available stages: {sorted(stage_names)}"
                    )
        return self


# ---------------------------------------------------------------------------
# Run-time results
# ---------------------------------------------------------------------------

class StageResult(BaseModel):
    """Captured result for one stage execution."""

    stage_name: str
    tool: str
    status: Literal["pending", "running", "success", "failed", "cached", "skipped"] = "pending"
    outputs: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    cache_key: Optional[str] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    logs: list[str] = Field(default_factory=list)

    def elapsed(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class RunManifest(BaseModel):
    """Persistent record of a pipeline run, written to the results directory."""

    run_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    pipeline_name: str
    pipeline_version: str = "1.0"
    status: Literal["pending", "running", "success", "failed", "partial"] = "pending"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: Optional[datetime] = None
    stages: list[StageResult] = Field(default_factory=list)
    work_dir: str = ""
    storage_root: str = ""

    def get_stage(self, name: str) -> Optional[StageResult]:
        for r in self.stages:
            if r.stage_name == name:
                return r
        return None

    def succeeded_stages(self) -> list[StageResult]:
        return [r for r in self.stages if r.status in ("success", "cached")]

    def failed_stages(self) -> list[StageResult]:
        return [r for r in self.stages if r.status == "failed"]


# ---------------------------------------------------------------------------
# Hardware probe (returned by hw_detect, stored in manifest)
# ---------------------------------------------------------------------------

class HardwareInfo(BaseModel):
    cpu_count: int
    total_ram_gb: float
    gpu_available: bool
    gpu_count: int = 0
    gpu_names: list[str] = Field(default_factory=list)
    cuda_version: Optional[str] = None

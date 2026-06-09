"""
BaseStage: abstract base class every foldchain stage tool must implement.
"""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from .storage import StorageBackend
    from ..schemas import StageConfig

logger = logging.getLogger("foldchain.stage")


@dataclass
class RunContext:
    """Execution context passed to every stage."""

    run_id: str
    work_dir: Path
    storage: "StorageBackend"
    hw_info: Any  # HardwareInfo
    dry_run: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def stage_dir(self, stage_name: str) -> Path:
        d = self.work_dir / stage_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log(self, msg: str, level: str = "info") -> None:
        getattr(logger, level)("[run=%s] %s", self.run_id, msg)


class BaseStage(ABC):
    """
    Abstract base class for all foldchain stage tools.

    Subclasses must:
      - Set the ``name`` class variable to the tool's registered name.
      - Implement ``run(inputs, config, ctx) -> dict``.

    Optional overrides:
      - ``validate_inputs``: raise ValueError with a descriptive message on bad inputs.
      - ``required_inputs``: list of input keys that must be present.
      - ``default_params``: merged with config.params before run().
    """

    name: ClassVar[str] = ""
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = ""
    required_inputs: ClassVar[list[str]] = []
    default_params: ClassVar[dict[str, Any]] = {}

    # Docker image used when running in container mode (override per stage)
    default_image: ClassVar[str] = ""

    @abstractmethod
    def run(
        self,
        inputs: dict[str, Any],
        config: "StageConfig",
        ctx: RunContext,
    ) -> dict[str, Any]:
        """
        Execute the stage.

        Args:
            inputs: Resolved input values ({{ref}} expressions already substituted).
            config: Stage configuration (params, gpu, timeout, …).
            ctx:    Run context (paths, storage, hardware info).

        Returns:
            Output dictionary. Values that are file paths should be absolute strings
            so they can be referenced by downstream stages.
        """

    def validate_inputs(
        self,
        inputs: dict[str, Any],
        config: "StageConfig",
    ) -> None:
        """Raise ValueError describing all missing or invalid inputs."""
        missing = [k for k in self.required_inputs if k not in inputs or inputs[k] is None]
        if missing:
            raise ValueError(
                f"Stage '{config.name}' (tool={self.name}) is missing required inputs: "
                f"{missing}. Got: {list(inputs.keys())}"
            )

    def merged_params(self, config: "StageConfig") -> dict[str, Any]:
        """Merge class-level defaults with per-stage config params."""
        return {**self.default_params, **config.params}

    def get_cache_key(
        self,
        inputs: dict[str, Any],
        config: "StageConfig",
    ) -> str:
        """
        Compute a deterministic cache key for this (inputs, params) combination.
        File-valued inputs are hashed by content so renamed paths don't bust the cache.
        """
        payload = {
            "tool": self.name,
            "version": self.version,
            "inputs": _hash_input_values(inputs),
            "params": config.params,
        }
        serialised = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(serialised.encode()).hexdigest()[:16]

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r} version={self.version!r}>"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_input_values(inputs: dict[str, Any]) -> dict[str, Any]:
    """Replace file paths with their SHA-256 content hash for stable cache keys."""
    result: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, (str, Path)):
            p = Path(str(v))
            if p.is_file():
                digest = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
                result[k] = f"file:{p.name}:{digest}"
                continue
        result[k] = v
    return result

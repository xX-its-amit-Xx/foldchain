"""
foldchain — composable orchestration for structural-biology drug-discovery pipelines.
"""

__version__ = "0.1.0"
__author__ = "Amit Shenoy"
__license__ = "GNU GPL v3.0"

from .core.dag import DAGExecutor, load_pipeline
from .core.registry import get_stage, list_stages, register_stage
from .core.stage import BaseStage, RunContext
from .schemas import PipelineConfig, RunManifest, StageConfig, StageResult

# Trigger built-in stage registration
import foldchain.stages  # noqa: F401, E402

__all__ = [
    "BaseStage",
    "DAGExecutor",
    "PipelineConfig",
    "RunContext",
    "RunManifest",
    "StageConfig",
    "StageResult",
    "get_stage",
    "list_stages",
    "load_pipeline",
    "register_stage",
]

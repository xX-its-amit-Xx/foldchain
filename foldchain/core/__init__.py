"""foldchain.core — orchestration internals."""

from .cache import CacheBackend
from .containers import ContainerRunError, run_in_container
from .dag import DAGExecutor, load_pipeline
from .hw_detect import probe as probe_hw
from .registry import get_stage, list_stages, register_stage
from .stage import BaseStage, RunContext
from .storage import StorageBackend

__all__ = [
    "BaseStage",
    "CacheBackend",
    "ContainerRunError",
    "DAGExecutor",
    "RunContext",
    "StorageBackend",
    "get_stage",
    "list_stages",
    "load_pipeline",
    "probe_hw",
    "register_stage",
    "run_in_container",
]

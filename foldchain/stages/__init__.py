"""
Built-in foldchain stages.

Import this package to trigger @register_stage decorators for all built-in tools.
The CLI and DAG executor import this automatically.
"""

from .dock import DiffDockStage, VinaDockStage
from .fold import FoldStage
from .rank import RankStage
from .rescore import GninaRescoreStage, VinaRescoreStage

__all__ = [
    "DiffDockStage",
    "FoldStage",
    "GninaRescoreStage",
    "RankStage",
    "VinaDockStage",
    "VinaRescoreStage",
]

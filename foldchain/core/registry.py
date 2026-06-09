"""
Stage registry: maps tool names to BaseStage subclasses.

Built-in stages are registered via the @register_stage decorator at import time.
Third-party stages register via the 'foldchain.stages' entry-point group in
their own package's pyproject.toml:

    [project.entry-points."foldchain.stages"]
    my_tool = "my_package.stages:MyStage"
"""

from __future__ import annotations

import importlib.metadata
import logging
from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from .stage import BaseStage

logger = logging.getLogger("foldchain.registry")

_REGISTRY: dict[str, Type["BaseStage"]] = {}
_ENTRY_POINTS_LOADED = False


def register_stage(cls: Type["BaseStage"]) -> Type["BaseStage"]:
    """
    Class decorator that registers a BaseStage subclass under its ``name``.

    Usage::

        @register_stage
        class MyStage(BaseStage):
            name = "my_tool"
            ...
    """
    if not cls.name:
        raise ValueError(f"{cls.__name__} must set a non-empty `name` class variable.")
    if cls.name in _REGISTRY:
        logger.debug("Re-registering stage '%s' (was %s).", cls.name, _REGISTRY[cls.name].__name__)
    _REGISTRY[cls.name] = cls
    logger.debug("Registered stage: %s -> %s", cls.name, cls.__name__)
    return cls


def get_stage(name: str) -> Type["BaseStage"]:
    """Return the registered stage class for *name*, loading entry points first."""
    _ensure_entry_points_loaded()
    if name not in _REGISTRY:
        available = sorted(_REGISTRY.keys())
        raise KeyError(
            f"No stage registered for tool '{name}'. "
            f"Available tools: {available}. "
            "Run `foldchain stages` to see all registered stages."
        )
    return _REGISTRY[name]


def list_stages() -> dict[str, Type["BaseStage"]]:
    """Return a copy of the full registry (loads entry points first)."""
    _ensure_entry_points_loaded()
    return dict(_REGISTRY)


def _ensure_entry_points_loaded() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    _load_entry_points()


def _load_entry_points() -> None:
    """Discover and import all stages registered via 'foldchain.stages' entry points."""
    try:
        eps = importlib.metadata.entry_points(group="foldchain.stages")
        for ep in eps:
            try:
                ep.load()  # import side-effect: @register_stage runs
                logger.debug("Loaded entry-point stage: %s", ep.name)
            except Exception as exc:
                logger.warning("Failed to load stage entry-point '%s': %s", ep.name, exc)
    except Exception as exc:
        logger.debug("Entry-point discovery failed (non-fatal): %s", exc)

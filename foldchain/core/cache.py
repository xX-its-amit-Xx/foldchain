"""
Result cache: skip re-running a stage when inputs and params are unchanged.

Cache entries are stored as JSON under ``{storage_root}/.cache/{cache_key}.json``.
The JSON contains the stage's output dictionary, so downstream stages can read
prior outputs without re-executing.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .storage import StorageBackend

logger = logging.getLogger("foldchain.cache")

_CACHE_PREFIX = ".cache"


class CacheBackend:
    """Thin cache layer over StorageBackend using content-addressed keys."""

    def __init__(self, storage: StorageBackend) -> None:
        self._storage = storage

    def lookup(self, cache_key: str) -> Optional[dict[str, Any]]:
        """Return cached outputs for *cache_key*, or None on cache miss."""
        rel = f"{_CACHE_PREFIX}/{cache_key}.json"
        if not self._storage.exists(rel):
            logger.debug("Cache miss: %s", cache_key)
            return None
        try:
            data = self._storage.load_json(rel)
            logger.info("Cache hit: %s", cache_key)
            return data
        except Exception as exc:
            logger.warning("Cache read error for key %s: %s — treating as miss.", cache_key, exc)
            return None

    def store(self, cache_key: str, outputs: dict[str, Any]) -> None:
        """Persist *outputs* under *cache_key*."""
        rel = f"{_CACHE_PREFIX}/{cache_key}.json"
        try:
            self._storage.save_json(rel, outputs)
            logger.debug("Cached outputs under key %s.", cache_key)
        except Exception as exc:
            logger.warning("Cache write error for key %s: %s — run will still succeed.", cache_key, exc)

    def invalidate(self, cache_key: str) -> bool:
        """Remove a cache entry. Returns True if it existed."""
        rel = f"{_CACHE_PREFIX}/{cache_key}.json"
        if self._storage.exists(rel):
            # fsspec file system delete
            try:
                self._storage._fs.rm(self._storage.full_path(rel))
                logger.info("Invalidated cache key: %s", cache_key)
                return True
            except Exception as exc:
                logger.warning("Could not delete cache entry %s: %s", cache_key, exc)
        return False

    def clear_all(self) -> int:
        """Delete all cache entries. Returns count removed."""
        prefix = self._storage.full_path(_CACHE_PREFIX)
        count = 0
        try:
            for path in self._storage._fs.ls(prefix, detail=False):
                self._storage._fs.rm(path)
                count += 1
        except FileNotFoundError:
            pass
        logger.info("Cleared %d cache entries.", count)
        return count

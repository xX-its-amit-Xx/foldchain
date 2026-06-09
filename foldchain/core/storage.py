"""
Storage backend: local filesystem and S3-compatible (MinIO) via fsspec.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import fsspec

from ..schemas import StorageConfig

logger = logging.getLogger("foldchain.storage")


class StorageBackend:
    """
    Thin wrapper around fsspec that provides artifact save/load operations
    for both local and S3-compatible storage.

    All paths are relative to ``config.root``.
    """

    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        self._fs, self._root = self._build_fs(config)
        logger.info("Storage backend: %s at %s", config.backend, self._root)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_bytes(self, rel_path: str, data: bytes) -> str:
        """Write raw bytes; return the full path/URI."""
        full = self._join(rel_path)
        self._makedirs(full)
        with self._fs.open(full, "wb") as f:
            f.write(data)
        logger.debug("Saved artifact: %s (%d bytes)", full, len(data))
        return full

    def save_text(self, rel_path: str, text: str) -> str:
        return self.save_bytes(rel_path, text.encode())

    def save_json(self, rel_path: str, obj: Any) -> str:
        return self.save_text(rel_path, json.dumps(obj, indent=2, default=str))

    def save_file(self, rel_path: str, local_path: str | Path) -> str:
        """Copy a local file to storage."""
        data = Path(local_path).read_bytes()
        return self.save_bytes(rel_path, data)

    def load_bytes(self, rel_path: str) -> bytes:
        full = self._join(rel_path)
        with self._fs.open(full, "rb") as f:
            return f.read()

    def load_text(self, rel_path: str) -> str:
        return self.load_bytes(rel_path).decode()

    def load_json(self, rel_path: str) -> Any:
        return json.loads(self.load_text(rel_path))

    def exists(self, rel_path: str) -> bool:
        return self._fs.exists(self._join(rel_path))

    def ls(self, rel_path: str = "") -> list[str]:
        full = self._join(rel_path)
        try:
            return self._fs.ls(full, detail=False)
        except FileNotFoundError:
            return []

    def full_path(self, rel_path: str) -> str:
        return self._join(rel_path)

    # ------------------------------------------------------------------
    # Convenience: save/load a stage run manifest
    # ------------------------------------------------------------------

    def save_manifest(self, run_id: str, manifest_dict: dict[str, Any]) -> str:
        return self.save_json(f"{run_id}/manifest.json", manifest_dict)

    def load_manifest(self, run_id: str) -> Optional[dict[str, Any]]:
        rel = f"{run_id}/manifest.json"
        if not self.exists(rel):
            return None
        return self.load_json(rel)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _join(self, rel_path: str) -> str:
        root = self._root.rstrip("/")
        rel = rel_path.lstrip("/")
        return f"{root}/{rel}" if rel else root

    def _makedirs(self, full_path: str) -> None:
        parent = "/".join(full_path.split("/")[:-1])
        if parent:
            self._fs.makedirs(parent, exist_ok=True)

    @staticmethod
    def _build_fs(config: StorageConfig):
        if config.backend == "local":
            fs = fsspec.filesystem("file")
            root = str(Path(config.root).expanduser().resolve())
            Path(root).mkdir(parents=True, exist_ok=True)
            return fs, root

        if config.backend == "s3":
            if not config.bucket:
                raise ValueError("StorageConfig.bucket is required for backend='s3'.")
            kwargs: dict[str, Any] = {}
            if config.endpoint_url:
                kwargs["endpoint_url"] = config.endpoint_url
            if config.access_key:
                kwargs["key"] = config.access_key
            if config.secret_key:
                kwargs["secret"] = config.secret_key
            fs = fsspec.filesystem("s3", **kwargs)
            root = f"s3://{config.bucket}/{config.root.lstrip('/')}"
            return fs, root

        raise ValueError(f"Unknown storage backend: {config.backend!r}. Use 'local' or 's3'.")

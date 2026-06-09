"""
Tests for foldchain.core.storage — local backend save/load, manifest persistence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foldchain.core.storage import StorageBackend
from foldchain.schemas import StorageConfig


@pytest.fixture()
def storage(tmp_path: Path) -> StorageBackend:
    return StorageBackend(StorageConfig(backend="local", root=str(tmp_path / "artifacts")))


class TestLocalStorage:
    def test_save_and_load_bytes(self, storage: StorageBackend):
        data = b"hello foldchain"
        storage.save_bytes("test/hello.bin", data)
        assert storage.load_bytes("test/hello.bin") == data

    def test_save_and_load_text(self, storage: StorageBackend):
        storage.save_text("run1/readme.txt", "Test content")
        assert storage.load_text("run1/readme.txt") == "Test content"

    def test_save_and_load_json(self, storage: StorageBackend):
        obj = {"run_id": "abc", "status": "success", "score": -9.2}
        storage.save_json("manifests/run1.json", obj)
        loaded = storage.load_json("manifests/run1.json")
        assert loaded["status"] == "success"
        assert loaded["score"] == pytest.approx(-9.2)

    def test_exists_true(self, storage: StorageBackend):
        storage.save_text("exists_check.txt", "yes")
        assert storage.exists("exists_check.txt") is True

    def test_exists_false(self, storage: StorageBackend):
        assert storage.exists("nonexistent/path.txt") is False

    def test_save_file_copies_content(self, storage: StorageBackend, tmp_path: Path):
        src = tmp_path / "source.pdb"
        src.write_text("ATOM 1 CA MET")
        storage.save_file("structures/receptor.pdb", src)
        loaded = storage.load_text("structures/receptor.pdb")
        assert "ATOM 1 CA MET" in loaded

    def test_ls_empty_prefix(self, storage: StorageBackend):
        result = storage.ls("empty_dir")
        assert result == []

    def test_ls_returns_files(self, storage: StorageBackend):
        storage.save_text("mydir/a.txt", "a")
        storage.save_text("mydir/b.txt", "b")
        files = storage.ls("mydir")
        assert len(files) == 2

    def test_save_manifest_and_load(self, storage: StorageBackend):
        manifest = {
            "run_id": "run42",
            "pipeline_name": "kinase-screen",
            "status": "success",
            "stages": [],
        }
        storage.save_manifest("run42", manifest)
        loaded = storage.load_manifest("run42")
        assert loaded is not None
        assert loaded["pipeline_name"] == "kinase-screen"

    def test_load_manifest_missing_returns_none(self, storage: StorageBackend):
        result = storage.load_manifest("nonexistent_run")
        assert result is None

    def test_invalid_backend_raises(self):
        # Pydantic enforces Literal["local", "s3"] before StorageBackend sees it
        with pytest.raises((ValueError, Exception)):
            StorageBackend(StorageConfig(backend="ftp"))  # type: ignore

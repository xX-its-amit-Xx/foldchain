"""
Tests for foldchain.core.cache — lookup, store, invalidate, clear.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from foldchain.core.cache import CacheBackend
from foldchain.core.storage import StorageBackend
from foldchain.schemas import StorageConfig


@pytest.fixture()
def cache(tmp_path: Path) -> CacheBackend:
    storage = StorageBackend(StorageConfig(backend="local", root=str(tmp_path / "results")))
    return CacheBackend(storage)


class TestCacheBackend:
    def test_miss_returns_none(self, cache: CacheBackend):
        result = cache.lookup("nonexistent_key_abc123")
        assert result is None

    def test_store_then_hit(self, cache: CacheBackend):
        key = "abc12345"
        data = {"structure_pdb": "/tmp/protein.pdb", "n_residues": 248}
        cache.store(key, data)
        result = cache.lookup(key)
        assert result == data

    def test_store_complex_outputs(self, cache: CacheBackend):
        key = "complex_key"
        data = {
            "poses_sdf": "/tmp/poses.sdf",
            "scores_csv": "/tmp/scores.csv",
            "best_score": -9.23,
            "n_poses": 27,
            "nested": {"a": 1},
        }
        cache.store(key, data)
        loaded = cache.lookup(key)
        assert loaded["best_score"] == pytest.approx(-9.23)
        assert loaded["nested"]["a"] == 1

    def test_invalidate_removes_entry(self, cache: CacheBackend):
        key = "del_key"
        cache.store(key, {"x": 1})
        assert cache.lookup(key) is not None
        removed = cache.invalidate(key)
        assert removed is True
        assert cache.lookup(key) is None

    def test_invalidate_nonexistent_returns_false(self, cache: CacheBackend):
        assert cache.invalidate("does_not_exist") is False

    def test_clear_all_removes_all_entries(self, cache: CacheBackend):
        for i in range(5):
            cache.store(f"key_{i}", {"data": i})
        n = cache.clear_all()
        assert n == 5
        for i in range(5):
            assert cache.lookup(f"key_{i}") is None

    def test_clear_all_on_empty_returns_zero(self, cache: CacheBackend):
        assert cache.clear_all() == 0


class TestCacheKeyStability:
    """Cache keys must be stable across calls for identical inputs."""

    def test_same_inputs_same_key(self, receptor_pdb: Path):
        from foldchain.stages.fold import FoldStage
        from foldchain.schemas import StageConfig

        stage = FoldStage()
        cfg = StageConfig(name="fold", tool="esmfold", params={"mode": "stub"})
        inputs = {"pdb_path": str(receptor_pdb)}

        key1 = stage.get_cache_key(inputs, cfg)
        key2 = stage.get_cache_key(inputs, cfg)
        assert key1 == key2

    def test_different_params_different_key(self, receptor_pdb: Path):
        from foldchain.stages.fold import FoldStage
        from foldchain.schemas import StageConfig

        stage = FoldStage()
        cfg1 = StageConfig(name="fold", tool="esmfold", params={"chunk_size": 64})
        cfg2 = StageConfig(name="fold", tool="esmfold", params={"chunk_size": 32})
        inputs = {"pdb_path": str(receptor_pdb)}

        assert stage.get_cache_key(inputs, cfg1) != stage.get_cache_key(inputs, cfg2)

    def test_different_file_content_different_key(self, tmp_path: Path):
        from foldchain.stages.fold import FoldStage
        from foldchain.schemas import StageConfig

        stage = FoldStage()
        cfg = StageConfig(name="fold", tool="esmfold", params={})

        pdb_a = tmp_path / "a.pdb"
        pdb_b = tmp_path / "b.pdb"
        pdb_a.write_text("ATOM A")
        pdb_b.write_text("ATOM B")

        key_a = stage.get_cache_key({"pdb_path": str(pdb_a)}, cfg)
        key_b = stage.get_cache_key({"pdb_path": str(pdb_b)}, cfg)
        assert key_a != key_b

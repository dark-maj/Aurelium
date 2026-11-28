"""
Aurelium - Phase 4: tests for src.faiss_index
Uses tiny hand-made vectors to verify normalization, persistence, and top-k search.
"""

import numpy as np
import pytest

from src.faiss_index import build_index, load_index, save_index, search_index


def test_build_and_search_exact_cosine() -> None:
    # Unnormalized vectors with different lengths; cosines with [1, 0] are 1.0, 0.0, 0.8
    emb = np.array(
        [
            [5.0, 0.0],
            [0.0, 2.0],
            [4.0, 3.0],
        ],
        dtype=np.float32,
    )
    ids = ["W1", "W2", "W3"]
    index = build_index(emb)

    hits = search_index(index, ids, np.array([2.0, 0.0], dtype=np.float32), k=3)[0]
    assert [pid for pid, _ in hits] == ["W1", "W3", "W2"]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[1][1] == pytest.approx(0.8, abs=1e-5)
    assert hits[2][1] == pytest.approx(0.0, abs=1e-5)


def test_save_and_load_roundtrip(tmp_path) -> None:
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ids = ["W10", "W20"]
    index = build_index(emb)

    index_dir = str(tmp_path / "faiss")
    save_index(index, ids, index_dir)
    loaded_index, loaded_ids = load_index(index_dir)

    assert loaded_ids == ids
    assert loaded_index.ntotal == 2
    hits = search_index(loaded_index, loaded_ids, np.array([0.0, 1.0], dtype=np.float32), k=1)[0]
    assert hits[0][0] == "W20"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_search_clamps_k_and_handles_batch() -> None:
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ids = ["W1", "W2"]
    index = build_index(emb)

    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    results = search_index(index, ids, queries, k=10)
    assert len(results) == 2
    assert len(results[0]) == 2
    assert results[0][0][0] == "W1"
    assert results[1][0][0] == "W2"


def test_build_index_rejects_empty() -> None:
    with pytest.raises(ValueError):
        build_index(np.empty((0, 4), dtype=np.float32))


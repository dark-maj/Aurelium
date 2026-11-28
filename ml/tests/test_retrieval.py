"""
Aurelium - Phase 4: tests for src.retrieval
Uses lightweight fake embedder and reranker objects so no models are downloaded.
"""

import numpy as np
import pytest

from src.faiss_index import build_index
from src.retrieval import format_paper_text, rank_papers, retrieve


class FakeEmbedder:
    """Returns a fixed 2D query vector."""

    def __init__(self, vec: np.ndarray):
        self.vec = vec

    def embed_texts(self, texts, batch_size=32, show_progress=True):
        return np.tile(self.vec, (len(texts), 1)).astype(np.float32)


class FakeReranker:
    """Scores papers higher when they contain the word 'attention'."""

    def score_pairs(self, query, texts):
        return [10.0 if "attention" in t.lower() else 1.0 for t in texts]


def test_format_paper_text() -> None:
    assert format_paper_text({"title": "A", "abstract": "B"}) == "A. B"
    assert format_paper_text({"title": "Only Title", "abstract": None}) == "Only Title"


def test_two_stage_retrieve_reranks_candidates() -> None:
    emb = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    ids = ["W1", "W2", "W3"]
    index = build_index(emb)

    papers = {
        "W1": {"id": "W1", "title": "Linear Algebra", "abstract": "Matrices"},
        "W2": {"id": "W2", "title": "Graph Attention", "abstract": "Attention on graphs"},
        "W3": {"id": "W3", "title": "Biology", "abstract": "Cells"},
    }

    results = retrieve(
        query="attention",
        index=index,
        ids=ids,
        papers_by_id=papers,
        embedder=FakeEmbedder(np.array([1.0, 0.0])),
        reranker=FakeReranker(),
        top_k_candidates=2,
        top_k_final=2,
        use_reranker=True,
    )

    # W1 had higher dense score (1.0 vs 0.994), but W2 wins after reranking
    assert [r["id"] for r in results] == ["W2", "W1"]
    assert results[0]["rerank_score"] == pytest.approx(10.0)
    assert results[1]["rerank_score"] == pytest.approx(1.0)


def test_retrieve_without_reranker_keeps_dense_order() -> None:
    emb = np.array([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
    ids = ["W1", "W2"]
    index = build_index(emb)
    papers = {"W1": {"id": "W1", "title": "First"}, "W2": {"id": "W2", "title": "Second"}}

    results = retrieve(
        query="test",
        index=index,
        ids=ids,
        papers_by_id=papers,
        embedder=FakeEmbedder(np.array([1.0, 0.0])),
        top_k_candidates=2,
        top_k_final=2,
        use_reranker=False,
    )
    assert [r["id"] for r in results] == ["W1", "W2"]
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_rank_papers() -> None:
    papers = [
        {"title": "Matrices", "abstract": ""},
        {"title": "Attention is All You Need", "abstract": "Transformers"},
    ]
    scores = rank_papers("attention", papers, reranker=FakeReranker())
    assert scores == [1.0, 10.0]


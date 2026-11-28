"""
Aurelium - Phase 4: Two-Stage Retrieval & Cross-Encoder Reranking
Stage 1 pulls top-k candidates from a FAISS index using SPECTER embeddings.
Stage 2 reranks those candidates with a Cross-Encoder for higher precision.
"""

import argparse
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.faiss_index import load_index, search_index

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def format_paper_text(paper: Dict[str, Any]) -> str:
    """Format a paper's title and abstract for cross-encoder scoring."""
    title = (paper.get("title") or "").strip()
    abstract = (paper.get("abstract") or "").strip()
    if title and abstract:
        return f"{title}. {abstract}"
    return title or abstract


class CrossEncoderReranker:
    """Scores (query, paper_text) pairs jointly with a Hugging Face Cross-Encoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, device: Optional[str] = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def score_pairs(self, query: str, texts: List[str]) -> List[float]:
        """Return relevance scores for each text paired with query."""
        if not texts:
            return []
        pairs = [(query, text) for text in texts]
        scores = self.model.predict(pairs)
        return [float(s) for s in scores]


def load_paper_lookup(parquet_path: str) -> Dict[str, Dict[str, Any]]:
    """Load clean_papers.parquet into a dict keyed by OpenAlex paper ID."""
    df = pd.read_parquet(parquet_path)
    records = df.to_dict(orient="records")
    return {rec["id"]: rec for rec in records if rec.get("id")}


def retrieve(
    query: str,
    index: Any,
    ids: List[str],
    papers_by_id: Dict[str, Dict[str, Any]],
    embedder: Any = None,
    reranker: Any = None,
    top_k_candidates: int = 20,
    top_k_final: int = 5,
    use_reranker: bool = True,
) -> List[Dict[str, Any]]:
    """
    Two-stage retrieval:
    1. Embed query with SPECTER and fetch top_k_candidates from FAISS.
    2. Rerank candidates with CrossEncoderReranker (unless use_reranker=False).
    Returns top_k_final paper dicts augmented with dense_score and score.
    """
    if not query.strip() or top_k_final <= 0:
        return []

    if embedder is None:
        from src.embed import SpecterEmbedder

        embedder = SpecterEmbedder()

    q_vec = embedder.embed_texts([query], batch_size=1, show_progress=False)
    hits = search_index(index, ids, q_vec, k=top_k_candidates)[0]

    candidates: List[Dict[str, Any]] = []
    for paper_id, dense_score in hits:
        paper = dict(papers_by_id.get(paper_id, {"id": paper_id}))
        paper["dense_score"] = float(dense_score)
        paper["score"] = float(dense_score)
        candidates.append(paper)

    if not candidates:
        return []

    if use_reranker:
        if reranker is None:
            reranker = CrossEncoderReranker()
        texts = [format_paper_text(p) for p in candidates]
        rerank_scores = reranker.score_pairs(query, texts)
        for paper, r_score in zip(candidates, rerank_scores):
            paper["rerank_score"] = float(r_score)
            paper["score"] = float(r_score)
        candidates.sort(key=lambda p: (p["rerank_score"], p["dense_score"]), reverse=True)

    return candidates[:top_k_final]


def rank_papers(
    query: str,
    papers: List[Dict[str, Any]],
    reranker: Any = None,
) -> List[float]:
    """
    Score an arbitrary list of papers against a query (implements RankerProtocol).
    Returns scores aligned with the input papers list.
    """
    if not papers:
        return []
    if reranker is None:
        reranker = CrossEncoderReranker()
    texts = [format_paper_text(p) for p in papers]
    return reranker.score_pairs(query, texts)


def main() -> None:
    """CLI entry point: run two-stage retrieval on the test or full corpus."""
    parser = argparse.ArgumentParser(description="Aurelium Phase 4: Two-Stage Retrieval")
    parser.add_argument("--query", default="transformer attention for graph neural networks", help="Search query")
    parser.add_argument("--index-dir", default="data/clean/faiss", help="FAISS index folder")
    parser.add_argument("--parquet", default="data/clean/clean_papers.parquet", help="Cleaned papers parquet")
    parser.add_argument("--candidates", type=int, default=10, help="Stage 1 FAISS candidate count")
    parser.add_argument("--k", type=int, default=3, help="Final top-k results to display")
    parser.add_argument("--no-rerank", action="store_true", help="Skip Stage 2 cross-encoder reranking")
    parser.add_argument("--test", action="store_true", help="Run on data/test/clean")
    args = parser.parse_args()

    if args.test:
        args.index_dir = "data/test/clean/faiss"
        args.parquet = "data/test/clean/clean_papers.parquet"

    print(f"=== Aurelium Retrieval {'(TEST MODE)' if args.test else ''} ===")
    index, ids = load_index(args.index_dir)
    papers_by_id = load_paper_lookup(args.parquet)

    results = retrieve(
        query=args.query,
        index=index,
        ids=ids,
        papers_by_id=papers_by_id,
        top_k_candidates=args.candidates,
        top_k_final=args.k,
        use_reranker=not args.no_rerank,
    )
    print(f"Query: {args.query}\n")
    for rank, paper in enumerate(results, start=1):
        title = (paper.get("title") or "Untitled")[:70]
        print(f"{rank}. [{paper['score']:.3f}] {paper['id'].rsplit('/', 1)[-1]} - {title}")


if __name__ == "__main__":
    main()


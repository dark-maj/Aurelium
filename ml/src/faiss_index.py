"""
Aurelium - Phase 4: FAISS Vector Index
Builds, saves, loads, and searches an exact inner-product FAISS index
over L2-normalized SPECTER paper embeddings.
"""

import argparse
import json
import os
from typing import List, Tuple

import faiss
import numpy as np

from src.similarity import l2_normalize, load_embeddings

INDEX_FILENAME = "papers.faiss"
IDS_FILENAME = "index_ids.json"


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build an exact FAISS IndexFlatIP from paper embeddings.
    L2-normalizes rows so inner product equals cosine similarity.
    """
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {emb.shape}")

    norm_emb = np.ascontiguousarray(l2_normalize(emb), dtype=np.float32)
    index = faiss.IndexFlatIP(norm_emb.shape[1])
    index.add(norm_emb)
    return index


def save_index(index: faiss.Index, ids: List[str], index_dir: str) -> None:
    """Persist the FAISS index and its aligned paper ID list to disk."""
    if index.ntotal != len(ids):
        raise ValueError(f"Index has {index.ntotal} vectors but {len(ids)} IDs")

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, INDEX_FILENAME))
    with open(os.path.join(index_dir, IDS_FILENAME), "w", encoding="utf-8") as f:
        json.dump(ids, f)


def load_index(index_dir: str) -> Tuple[faiss.Index, List[str]]:
    """Load a persisted FAISS index and its aligned paper ID list."""
    index = faiss.read_index(os.path.join(index_dir, INDEX_FILENAME))
    with open(os.path.join(index_dir, IDS_FILENAME), "r", encoding="utf-8") as f:
        ids = json.load(f)

    if index.ntotal != len(ids):
        raise ValueError(f"Index has {index.ntotal} vectors but {len(ids)} IDs")
    return index, ids


def search_index(
    index: faiss.Index,
    ids: List[str],
    query_vectors: np.ndarray,
    k: int = 5,
) -> List[List[Tuple[str, float]]]:
    """
    Search the FAISS index for the top-k nearest papers per query vector.
    Returns a list (one per query) of (paper_id, cosine_score) tuples, best first.
    """
    q = np.asarray(query_vectors, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)

    n_queries = q.shape[0]
    if n_queries == 0 or index.ntotal == 0 or k <= 0:
        return [[] for _ in range(n_queries)]

    k = min(k, index.ntotal)
    q_norm = np.ascontiguousarray(l2_normalize(q), dtype=np.float32)
    scores, indices = index.search(q_norm, k)

    results: List[List[Tuple[str, float]]] = []
    for row_scores, row_indices in zip(scores, indices):
        hits = [
            (ids[int(idx)], float(score))
            for idx, score in zip(row_indices, row_scores)
            if idx != -1
        ]
        results.append(hits)
    return results


def main() -> None:
    """CLI entry point: build, save, reload, and smoke-test a FAISS index."""
    parser = argparse.ArgumentParser(description="Aurelium Phase 4: FAISS Index Builder")
    parser.add_argument("--clean-dir", default="data/clean", help="Folder with embeddings.npy and embedding_ids.json")
    parser.add_argument("--index-dir", default="data/clean/faiss", help="Folder to save papers.faiss and index_ids.json")
    parser.add_argument("--k", type=int, default=3, help="Top-k hits to display in smoke test")
    parser.add_argument("--test", action="store_true", help="Run on data/test/clean")
    args = parser.parse_args()

    if args.test:
        args.clean_dir = "data/test/clean"
        args.index_dir = "data/test/clean/faiss"

    print(f"=== Aurelium FAISS Index {'(TEST MODE)' if args.test else ''} ===")
    emb, ids = load_embeddings(args.clean_dir)
    index = build_index(emb)
    save_index(index, ids, args.index_dir)

    reloaded_index, reloaded_ids = load_index(args.index_dir)
    print(f"Saved and reloaded index with {reloaded_index.ntotal} vectors (dim={reloaded_index.d})")

    hits = search_index(reloaded_index, reloaded_ids, emb[0], k=args.k)[0]
    print(f"\nQuery: {reloaded_ids[0].rsplit('/', 1)[-1]}")
    for paper_id, score in hits:
        print(f"  {score:.3f}  {paper_id.rsplit('/', 1)[-1]}")


if __name__ == "__main__":
    main()


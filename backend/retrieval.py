"""
retrieval.py
Step 6: Implement both retrieval pipelines fairly and transparently:
- Pipeline A (Naive RAG baseline): Dense vector search in ChromaDB only -> Top 3 chunks.
- Pipeline B (Required Hybrid RAG): BM25 keyword search + Dense vector search
  merged with explicit Reciprocal Rank Fusion (RRF) -> Top 3 unique chunks.

No framework abstractions are used so every step (BM25, cosine similarity, RRF)
is easy to read and explain during a classroom viva.
"""

import re
import time
import numpy as np
from rank_bm25 import BM25Okapi

from backend.config import CANDIDATE_POOL_SIZE, RRF_K, TOP_K


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Straightforward tokenizer for BM25:
    - Lowercases text
    - Preserves alphanumeric tokens including numbers (e.g., '75', '10', '30', 'rs')
    - Strips surrounding punctuation cleanly
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index(chunks: list[dict]) -> dict:
    """
    Build a BM25Okapi index over the exact same chunk corpus stored in ChromaDB.
    Stores parallel lists of chunk IDs and chunk metadata for direct lookup.
    """
    tokenized_corpus = [tokenize_for_bm25(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    chunks_by_id = {c["id"]: c for c in chunks}
    chunk_ids = [c["id"] for c in chunks]
    return {
        "bm25": bm25,
        "chunk_ids": chunk_ids,
        "chunks_by_id": chunks_by_id,
    }


def dense_search(
    query: str,
    model,
    collection,
    top_n: int = CANDIDATE_POOL_SIZE,
) -> tuple[list[dict], np.ndarray]:
    """
    Embed the query with the same SBERT model and query ChromaDB using cosine distance.
    Returns (ranked_candidates, query_vector).
    Note: ChromaDB cosine distance = 1 - cosine_similarity, so similarity = 1 - distance.
    """
    query_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    total_docs = collection.count()
    n_results = min(top_n, total_docs) if total_docs > 0 else 0
    if n_results == 0:
        return [], query_vec

    raw = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    candidates = []
    ids = raw["ids"][0]
    docs = raw["documents"][0]
    metas = raw["metadatas"][0]
    dists = raw["distances"][0]

    for rank, (chunk_id, text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
        candidates.append(
            {
                "id": chunk_id,
                "text": text,
                "page": int(meta["page"]),
                "source": str(meta["source"]),
                "dense_rank": rank,
                "dense_score": cosine_sim,
            }
        )

    return candidates, query_vec


def bm25_search(
    query: str,
    bm25_index: dict,
    top_n: int = CANDIDATE_POOL_SIZE,
) -> list[dict]:
    """
    Score all chunks using BM25Okapi keyword matching and return the top_n ranked results.
    Uses deterministic tie-breaking by chunk_id if BM25 scores are equal.
    Only documents with positive BM25 score (> 0) receive a BM25 rank.
    """
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    scores = bm25_index["bm25"].get_scores(query_tokens)
    chunk_ids = bm25_index["chunk_ids"]
    chunks_by_id = bm25_index["chunks_by_id"]

    # Sort descending by BM25 score, then ascending by chunk_id for deterministic ties
    scored_pairs = [
        (float(score), cid)
        for cid, score in zip(chunk_ids, scores)
        if float(score) > 0.0
    ]
    scored_pairs.sort(key=lambda item: (-item[0], item[1]))

    results = []
    for rank, (score, cid) in enumerate(scored_pairs[:top_n], start=1):
        chunk = chunks_by_id[cid]
        results.append(
            {
                "id": cid,
                "text": chunk["text"],
                "page": int(chunk["page"]),
                "source": str(chunk["source"]),
                "bm25_rank": rank,
                "bm25_score": score,
            }
        )
    return results


def reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    rrf_k: int = RRF_K,
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Explicit Reciprocal Rank Fusion (RRF) over dense and BM25 candidate rankings.

    Formula:
        RRF_score(doc) = sum over lists of 1 / (k + rank)
    - Uses 1-based ranks.
    - Configurable constant k (default 60).
    - Missing document in a ranking contributes 0.0 for that ranking.
    - Deterministic tie-breaking: (-rrf_score, -dense_score, chunk_id).
    - Returns only the top_k unique chunks (default 3).
    """
    merged = {}

    for item in dense_results:
        cid = item["id"]
        rank = item["dense_rank"]
        merged[cid] = {
            "id": cid,
            "text": item["text"],
            "page": item["page"],
            "source": item["source"],
            "dense_rank": rank,
            "dense_score": float(item["dense_score"]),
            "bm25_rank": None,
            "bm25_score": 0.0,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    for item in bm25_results:
        cid = item["id"]
        rank = item["bm25_rank"]
        contribution = 1.0 / (rrf_k + rank)

        if cid in merged:
            merged[cid]["bm25_rank"] = rank
            merged[cid]["bm25_score"] = float(item["bm25_score"])
            merged[cid]["rrf_score"] += contribution
        else:
            merged[cid] = {
                "id": cid,
                "text": item["text"],
                "page": item["page"],
                "source": item["source"],
                "dense_rank": None,
                "dense_score": 0.0,
                "bm25_rank": rank,
                "bm25_score": float(item["bm25_score"]),
                "rrf_score": contribution,
            }

    fused_list = list(merged.values())
    # Deterministic sort: highest RRF score, then highest dense score, then chunk ID
    fused_list.sort(key=lambda x: (-x["rrf_score"], -x["dense_score"], x["id"]))
    return fused_list[:top_k]


def _fill_missing_dense_scores(
    chunks: list[dict],
    query_vec: np.ndarray,
    model,
) -> None:
    """
    If a chunk entered the final top 3 solely from BM25 (outside the dense pool),
    compute its exact cosine similarity against query_vec so the refusal relevance
    check always operates on true cosine similarity scores.
    """
    for item in chunks:
        if item["dense_rank"] is None:
            doc_vec = model.encode([item["text"]], normalize_embeddings=True, show_progress_bar=False)[0]
            item["dense_score"] = max(0.0, min(1.0, float(np.dot(query_vec, doc_vec))))


def retrieve_naive(
    query: str,
    model,
    collection,
    top_k: int = TOP_K,
) -> dict:
    """
    Pipeline A (Naive RAG baseline): Dense ChromaDB vector similarity ONLY.
    Does not use BM25 or Reciprocal Rank Fusion.
    """
    start = time.perf_counter()
    dense_candidates, _ = dense_search(query, model, collection, top_n=top_k)
    elapsed = time.perf_counter() - start

    results = []
    for item in dense_candidates[:top_k]:
        results.append(
            {
                "id": item["id"],
                "text": item["text"],
                "page": item["page"],
                "source": item["source"],
                "dense_rank": item["dense_rank"],
                "dense_score": item["dense_score"],
                "bm25_rank": None,
                "bm25_score": None,
                "rrf_score": None,
            }
        )

    max_dense = max((r["dense_score"] for r in results), default=0.0)
    return {
        "mode": "naive",
        "query": query,
        "chunks": results,
        "max_dense_score": max_dense,
        "retrieval_time_seconds": elapsed,
    }


def retrieve_hybrid(
    query: str,
    model,
    collection,
    bm25_index: dict,
    top_k: int = TOP_K,
    rrf_k: int = RRF_K,
    pool_size: int = CANDIDATE_POOL_SIZE,
) -> dict:
    """
    Pipeline B (Required Hybrid RAG):
    1. Retrieve dense candidates from ChromaDB
    2. Retrieve BM25 keyword candidates
    3. Merge with Reciprocal Rank Fusion (k=60)
    4. Return final top 3 unique chunks
    """
    start = time.perf_counter()
    dense_candidates, query_vec = dense_search(query, model, collection, top_n=pool_size)
    bm25_candidates = bm25_search(query, bm25_index, top_n=pool_size)
    top_chunks = reciprocal_rank_fusion(
        dense_results=dense_candidates,
        bm25_results=bm25_candidates,
        rrf_k=rrf_k,
        top_k=top_k,
    )
    _fill_missing_dense_scores(top_chunks, query_vec, model)
    elapsed = time.perf_counter() - start

    max_dense = max((r["dense_score"] for r in top_chunks), default=0.0)
    return {
        "mode": "hybrid",
        "query": query,
        "chunks": top_chunks,
        "max_dense_score": max_dense,
        "retrieval_time_seconds": elapsed,
    }


def print_step6_summary(retrieval_result: dict) -> None:
    """Print the required Step 6 Hybrid Search ranking table."""
    print("========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    print(f"Question: {retrieval_result['query']}")
    print("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for rank, c in enumerate(retrieval_result["chunks"], start=1):
        d_rank = str(c["dense_rank"]) if c["dense_rank"] is not None else "-"
        b_rank = str(c["bm25_rank"]) if c["bm25_rank"] is not None else "-"
        rrf = f"{c['rrf_score']:.6f}" if c["rrf_score"] is not None else "-"
        print(f"{rank:>4} | {c['id']:>8} | {c['page']:>4} | {d_rank:>10} | {b_rank:>9} | {rrf}")
    print()

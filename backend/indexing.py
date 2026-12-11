"""
indexing.py
Steps 4 & 5: Generate SBERT embeddings (all-MiniLM-L6-v2, 384 dims) and
persist them in ChromaDB using cosine distance.
"""

import time
from pathlib import Path
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    EXPECTED_EMBEDDING_DIM,
)

# Module-level cached embedding model so we never reload SBERT per query
_CACHED_MODEL = None


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load SentenceTransformer once and reuse across indexing and querying."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        _CACHED_MODEL = SentenceTransformer(model_name)
    return _CACHED_MODEL


def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> dict:
    """
    Generate normalized 384-dimensional embeddings for every semantic chunk.
    Returns embeddings matrix and timing/dimension metadata.
    """
    texts = [chunk["text"] for chunk in chunks]
    start = time.perf_counter()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    elapsed = time.perf_counter() - start

    embeddings_array = np.asarray(embeddings, dtype=np.float32)
    if embeddings_array.ndim != 2 or embeddings_array.shape[1] != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"Expected embedding shape (N, {EXPECTED_EMBEDDING_DIM}), "
            f"got {embeddings_array.shape}"
        )

    return {
        "embeddings": embeddings_array,
        "dimension": int(embeddings_array.shape[1]),
        "count": int(embeddings_array.shape[0]),
        "time_seconds": elapsed,
    }


def get_chroma_client(chroma_dir: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    """Create or open a persistent ChromaDB client on disk."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def build_chroma_index(
    chunks: list[dict],
    embeddings: np.ndarray,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    fresh: bool = False,
):
    """
    Store chunks and their embeddings in a persistent ChromaDB collection using cosine distance.
    - When fresh=True, deletes any prior collection first for a clean rebuild.
    - Ensures no duplicate IDs and verifies stored count equals len(chunks).
    """
    client = get_chroma_client(chroma_dir)

    if fresh:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # If reusing an existing collection that already matches our chunk IDs, keep it
    if not fresh and collection.count() == len(chunks):
        existing_ids = set(collection.get(include=[])["ids"])
        expected_ids = {c["id"] for c in chunks}
        if existing_ids == expected_ids:
            return collection

    # Rebuild cleanly so repeated executions never duplicate or leave stale vectors
    if collection.count() > 0:
        client.delete_collection(name=collection_name)
        collection = client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [{"page": int(c["page"]), "source": str(c["source"])} for c in chunks]
    vectors = embeddings.tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=vectors,
        metadatas=metadatas,
    )

    if collection.count() != len(chunks):
        raise RuntimeError(
            f"ChromaDB count mismatch: expected {len(chunks)}, stored {collection.count()}"
        )

    return collection


def load_chroma_collection(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
):
    """Load an existing persistent ChromaDB collection for query mode."""
    client = get_chroma_client(chroma_dir)
    return client.get_collection(name=collection_name)


def print_step4_summary(embed_info: dict) -> None:
    """Print the required Step 4 embedding summary."""
    print("========== STEP 4: EMBED ==========")
    print(f"Model: {EMBEDDING_MODEL_NAME} (SBERT)")
    print(f"Embedding dimension: {embed_info['dimension']}")
    print(f"Vectors created: {embed_info['count']}")
    print(f"Time taken: {embed_info['time_seconds']:.3f} s")
    print()


def print_step5_summary(collection) -> None:
    """Print the required Step 5 vector store summary."""
    space = (collection.metadata or {}).get("hnsw:space", "cosine")
    print("========== STEP 5: VECTOR STORE ==========")
    print("Store: ChromaDB")
    print(f"Collection / index name: {collection.name}")
    print(f"Vectors stored: {collection.count()}")
    print(f"Distance metric: {space}")
    print()

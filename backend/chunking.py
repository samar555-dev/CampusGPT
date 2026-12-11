"""
chunking.py
Step 3: Genuine Semantic Chunking using Sentence Transformers (all-MiniLM-L6-v2).

How the semantic chunking algorithm works (plain Python, no LangChain):
1. Split each page into sentences (handling abbreviations like "Rs." and decimals like "8.50").
2. Embed every sentence on the page with all-MiniLM-L6-v2 (normalized vectors).
3. Compute cosine similarity between neighboring sentences i and i+1
   (dot product of L2-normalized vectors).
4. Start a new chunk when cosine similarity drops below similarity_threshold (0.30)
   AND the current chunk has reached min_chunk_chars (120), OR when adding the next
   sentence would exceed max_chunk_chars (700).
5. If a single sentence itself exceeds max_chunk_chars, split it explicitly at
   clause punctuation/word boundaries so no content is silently lost.
6. Merge undersized chunks (< min_chunk_chars) with an adjacent chunk on the SAME page
   (cross-page merging is strictly disabled so every chunk has one exact page number).
7. Assign deterministic IDs (e.g. p03_c01) and preserve {id, text, page, source}.
"""

import json
import re
from pathlib import Path
import numpy as np

from backend.config import (
    CHUNKS_PATH,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    SIMILARITY_THRESHOLD,
)


def split_into_sentences(text: str) -> list[str]:
    """
    Split cleaned page text into sentences.
    Protects abbreviations (Rs., Dr., Mr., Ms., Prof., etc.) and decimal numbers
    (e.g., 7.50, 8.5) from accidental mid-sentence splits.
    """
    if not text.strip():
        return []

    # Split first by paragraph breaks so headings/sections start cleanly
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = []

    protected_abbrev = re.compile(r"\b(Rs|Dr|Mr|Ms|Mrs|Prof|No|St|Ext|ext)\.$")

    for para in paragraphs:
        # Candidate split on sentence-ending punctuation followed by whitespace and capital/digit
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", para)
        buffer = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if buffer:
                # Rejoin if previous fragment ended with a protected abbreviation
                if protected_abbrev.search(buffer):
                    buffer = f"{buffer} {part}"
                else:
                    sentences.append(buffer)
                    buffer = part
            else:
                buffer = part
        if buffer:
            sentences.append(buffer)

    return sentences


def split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """
    Explicitly split a single sentence that exceeds max_chars at clause boundaries
    (semicolons, commas) or word boundaries so no text is truncated or lost.
    """
    if len(sentence) <= max_chars:
        return [sentence]

    pieces = []
    remaining = sentence.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        # Prefer splitting at semicolon, comma, or space near the end of window
        split_idx = max(window.rfind("; "), window.rfind(", "), window.rfind(" "))
        if split_idx < max_chars // 3:
            split_idx = max_chars
        pieces.append(remaining[:split_idx].strip())
        remaining = remaining[split_idx:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1D vectors:
    cos(theta) = (a . b) / (||a|| * ||b||)
    """
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def semantic_chunk_page(
    page_text: str,
    page_number: int,
    source_file: str,
    model,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
) -> list[dict]:
    """
    Perform genuine semantic chunking on a single PDF page.
    Never merges text across page boundaries.
    """
    raw_sentences = split_into_sentences(page_text)
    if not raw_sentences:
        return []

    # Handle any single sentence longer than max_chunk_chars explicitly
    sentences = []
    for sent in raw_sentences:
        sentences.extend(split_oversized_sentence(sent, max_chunk_chars))

    # Generate normalized embeddings for every sentence on this page
    sent_embeddings = model.encode(sentences, normalize_embeddings=True)

    # Calculate similarity between each pair of neighboring sentences
    neighbor_sims = []
    for i in range(len(sentences) - 1):
        sim = cosine_similarity(sent_embeddings[i], sent_embeddings[i + 1])
        neighbor_sims.append(sim)

    # Group sentences into semantic chunks
    raw_chunks = []
    current_group = [sentences[0]]
    current_len = len(sentences[0])

    for i in range(1, len(sentences)):
        next_sent = sentences[i]
        sim_to_prev = neighbor_sims[i - 1]
        projected_len = current_len + 1 + len(next_sent)

        # Split when semantic similarity drops below threshold (and current chunk isn't tiny)
        # OR when adding the next sentence exceeds max_chunk_chars.
        semantic_break = sim_to_prev < similarity_threshold and current_len >= min_chunk_chars
        size_break = projected_len > max_chunk_chars

        if semantic_break or size_break:
            raw_chunks.append(" ".join(current_group))
            current_group = [next_sent]
            current_len = len(next_sent)
        else:
            current_group.append(next_sent)
            current_len = projected_len

    if current_group:
        raw_chunks.append(" ".join(current_group))

    # Merge undersized chunks (< min_chunk_chars) within THIS SAME PAGE only
    merged_chunks = []
    for chunk_text in raw_chunks:
        if (
            merged_chunks
            and len(chunk_text) < min_chunk_chars
            and len(merged_chunks[-1]) + 1 + len(chunk_text) <= max_chunk_chars
        ):
            merged_chunks[-1] = f"{merged_chunks[-1]} {chunk_text}"
        elif (
            merged_chunks
            and len(merged_chunks[-1]) < min_chunk_chars
            and len(merged_chunks[-1]) + 1 + len(chunk_text) <= max_chunk_chars
        ):
            merged_chunks[-1] = f"{merged_chunks[-1]} {chunk_text}"
        else:
            merged_chunks.append(chunk_text)

    # If the very first chunk is still undersized and can fit with the second chunk, merge forward
    if (
        len(merged_chunks) >= 2
        and len(merged_chunks[0]) < min_chunk_chars
        and len(merged_chunks[0]) + 1 + len(merged_chunks[1]) <= max_chunk_chars
    ):
        merged_chunks[1] = f"{merged_chunks[0]} {merged_chunks[1]}"
        merged_chunks.pop(0)

    # Build final chunk dicts with deterministic IDs like p03_c01
    page_chunks = []
    for idx, text in enumerate(merged_chunks, start=1):
        chunk_id = f"p{page_number:02d}_c{idx:02d}"
        page_chunks.append(
            {
                "id": chunk_id,
                "text": text.strip(),
                "page": page_number,
                "source": source_file,
                "char_length": len(text.strip()),
            }
        )

    return page_chunks


def build_semantic_chunks(
    clean_result: dict,
    model,
    output_path: Path = CHUNKS_PATH,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
    force: bool = False,
) -> list[dict]:
    """
    Run semantic chunking across all cleaned pages independently (no cross-page chunks).
    Saves chunks to storage/chunks.json and returns the list of chunk dictionaries.
    """
    if output_path.exists() and not force:
        with open(output_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached:
            return cached

    all_chunks = []
    for page_record in clean_result["pages"]:
        page_chunks = semantic_chunk_page(
            page_text=page_record["text"],
            page_number=page_record["page"],
            source_file=page_record["source"],
            model=model,
            similarity_threshold=similarity_threshold,
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
        )
        all_chunks.extend(page_chunks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    return all_chunks


def print_step3_summary(
    chunks: list[dict],
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
) -> None:
    """Print the required Step 3 semantic chunking summary."""
    lengths = [len(c["text"]) for c in chunks]
    min_len = min(lengths) if lengths else 0
    avg_len = sum(lengths) / len(lengths) if lengths else 0.0
    max_len = max(lengths) if lengths else 0

    print("========== STEP 3: CHUNK (SEMANTIC) ==========")
    print("Method: Semantic Chunking")
    print(
        f"Parameters: similarity_threshold={similarity_threshold}, "
        f"min_chars={min_chunk_chars}, max_chars={max_chunk_chars}, cross_page=False"
    )
    print(f"Number of chunks: {len(chunks)}")
    print("Chunk length (characters):")
    print(f"min {min_len} | avg {avg_len:.1f} | max {max_len}")

    for idx in range(min(2, len(chunks))):
        c = chunks[idx]
        print(f"--- Sample chunk {idx + 1} ---")
        print(f"id: {c['id']}")
        print(f"metadata: page {c['page']}, source={c['source']}")
        print(c["text"])
    print()

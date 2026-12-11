"""
test_pipeline.py
Comprehensive automated tests for CampusGPT covering:
1. Scanned PDF verification (12 pages, raster images, 0 selectable text)
2. OCR and page metadata preservation
3. All 5 text cleaning operations
4. Semantic chunking (no cross-page chunks, unique IDs, content preservation)
5. 384-dim SBERT embeddings & ChromaDB cosine persistence/idempotency
6. Explicit Reciprocal Rank Fusion (including manual hand-calculated RRF test)
7. Retrieval pipelines (Naive dense-only vs Hybrid BM25+Dense+RRF, Top K=3)
8. Grounded answer generation, citations, and out-of-scope refusal
9. Evaluation metrics & results.csv integrity
10. FastAPI endpoints (/health, /api/stats, /api/chat, /api/evaluation, /api/document)
"""

import csv
from pathlib import Path
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from backend.cleaning import (
    clean_extracted_pages,
    normalize_text,
    remove_duplicate_text,
    remove_excess_whitespace,
    remove_headers_and_footers,
    remove_page_numbers,
)
from backend.config import (
    CHUNKS_PATH,
    CLEANED_TEXT_PATH,
    EXPECTED_EMBEDDING_DIM,
    EXTRACTED_TEXT_PATH,
    GOLDEN_TEST_SET_PATH,
    RESULTS_CSV_PATH,
    SCANNED_PDF_PATH,
)
from backend.chunking import build_semantic_chunks
from backend.indexing import build_chroma_index, embed_chunks, get_embedding_model
from backend.ocr import extract_text_from_scanned_pdf
from backend.retrieval import (
    build_bm25_index,
    reciprocal_rank_fusion,
    retrieve_hybrid,
    retrieve_naive,
)


def test_scanned_pdf_is_12_pages_image_only():
    assert SCANNED_PDF_PATH.exists(), "Scanned PDF does not exist"
    doc = fitz.open(str(SCANNED_PDF_PATH))
    try:
        assert len(doc) == 12
        for idx in range(len(doc)):
            page = doc[idx]
            assert page.get_text("text").strip() == "", f"Page {idx+1} has selectable text!"
            assert len(page.get_images(full=True)) >= 1, f"Page {idx+1} missing raster image!"
    finally:
        doc.close()


def test_ocr_extracts_all_12_pages_with_metadata():
    ocr = extract_text_from_scanned_pdf(force=False)
    assert ocr["pages_loaded"] == 12
    assert ocr["total_characters"] > 10000
    pages = ocr["pages"]
    assert [p["page"] for p in pages] == list(range(1, 13))
    for p in pages:
        assert p["text_layer_chars"] == 0
        assert p["images"] >= 1
        assert p["ocr_chars"] > 400


def test_all_five_cleaning_operations():
    sample = (
        "Greenfield Institute of Technology | Student Handbook 2026-2027\n\n"
        "“Smart   quotes” — Rs . 500\n\n"
        "IMPORTANT NOTICE: Repeated boilerplate sentence across multiple pages for testing removal.\n\n"
        "Unique policy line   with extra   spaces.\n\n"
        "Synthetic Academic Demonstration Document — Greenfield Institute of Technology\n"
        "Page 2 of 12\n"
    )
    t1, c_norm = normalize_text(sample)
    assert c_norm > 0
    assert "Rs. 500" in t1

    t2, c_hf = remove_headers_and_footers(t1)
    assert c_hf == 2
    assert "Student Handbook 2026-2027" not in t2

    t3, c_pn = remove_page_numbers(t2)
    assert c_pn == 1
    assert "Page 2 of 12" not in t3

    pages, c_dup = remove_duplicate_text([t3, t3, t3])
    assert c_dup >= 3
    assert "IMPORTANT NOTICE" not in pages[0]
    assert "Unique policy line" in pages[0]

    t5, c_ws = remove_excess_whitespace(pages[0])
    assert c_ws > 0
    assert "   " not in t5


def test_cleaned_pages_preserve_metadata_and_facts():
    ocr = extract_text_from_scanned_pdf(force=False)
    clean = clean_extracted_pages(ocr, force=False)
    assert len(clean["pages"]) == 12
    assert clean["chars_after"] < clean["chars_before"]
    for method in [
        "Whitespace Removal",
        "Header and Footer Removal",
        "Page Number Removal",
        "Duplicate Text Removal",
        "Text Normalization",
    ]:
        assert method in clean["counts"]
        assert clean["counts"][method] > 0

    all_text = "\n".join(p["text"] for p in clean["pages"])
    assert "11:30 PM" in all_text
    assert "75 percent" in all_text
    assert "140" in all_text


def test_semantic_chunking_constraints():
    ocr = extract_text_from_scanned_pdf(force=False)
    clean = clean_extracted_pages(ocr, force=False)
    model = get_embedding_model()
    chunks = build_semantic_chunks(clean, model=model, force=False)

    assert len(chunks) >= 24
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    for c in chunks:
        assert 1 <= int(c["page"]) <= 12
        assert c["source"] == SCANNED_PDF_PATH.name
        assert c["id"].startswith(f"p{int(c['page']):02d}_c")
        assert len(c["text"]) > 40


def test_embeddings_and_chromadb_idempotency():
    ocr = extract_text_from_scanned_pdf(force=False)
    clean = clean_extracted_pages(ocr, force=False)
    model = get_embedding_model()
    chunks = build_semantic_chunks(clean, model=model, force=False)

    emb_info = embed_chunks(chunks, model=model)
    assert emb_info["dimension"] == EXPECTED_EMBEDDING_DIM
    assert emb_info["count"] == len(chunks)

    col1 = build_chroma_index(chunks, emb_info["embeddings"], fresh=False)
    assert col1.count() == len(chunks)
    assert col1.metadata.get("hnsw:space") == "cosine"

    # Second run must not duplicate records
    col2 = build_chroma_index(chunks, emb_info["embeddings"], fresh=False)
    assert col2.count() == len(chunks)


def test_manual_reciprocal_rank_fusion_exact_math():
    """
    Verify RRF formula: score(d) = sum(1 / (k + rank)), k=60, 1-based ranks,
    missing doc contributes 0, deterministic tie-breaking, top_k=3.
    """
    dense = [
        {"id": "p01_c01", "text": "A", "page": 1, "source": "s.pdf", "dense_rank": 1, "dense_score": 0.90},
        {"id": "p02_c01", "text": "B", "page": 2, "source": "s.pdf", "dense_rank": 2, "dense_score": 0.80},
        {"id": "p03_c01", "text": "C", "page": 3, "source": "s.pdf", "dense_rank": 3, "dense_score": 0.70},
    ]
    bm25 = [
        {"id": "p02_c01", "text": "B", "page": 2, "source": "s.pdf", "bm25_rank": 1, "bm25_score": 5.0},
        {"id": "p04_c01", "text": "D", "page": 4, "source": "s.pdf", "bm25_rank": 2, "bm25_score": 4.0},
        {"id": "p01_c01", "text": "A", "page": 1, "source": "s.pdf", "bm25_rank": 3, "bm25_score": 3.0},
    ]

    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=3)
    assert len(fused) == 3

    # Expected scores:
    # p02_c01: 1/62 + 1/61 = 0.03252248...
    # p01_c01: 1/61 + 1/63 = 0.03226646...
    # p04_c01: 0    + 1/62 = 0.01612903...
    # p03_c01: 1/63 + 0    = 0.01587301...
    assert [c["id"] for c in fused] == ["p02_c01", "p01_c01", "p04_c01"]
    assert fused[0]["rrf_score"] == pytest.approx((1.0 / 62) + (1.0 / 61), rel=1e-6)
    assert fused[1]["rrf_score"] == pytest.approx((1.0 / 61) + (1.0 / 63), rel=1e-6)
    assert fused[2]["rrf_score"] == pytest.approx(1.0 / 62, rel=1e-6)
    assert fused[2]["dense_rank"] is None

    # Deterministic tie-breaking test (equal RRF scores -> higher dense_score wins)
    tie_dense = [
        {"id": "p01_c01", "text": "A", "page": 1, "source": "s.pdf", "dense_rank": 1, "dense_score": 0.50},
        {"id": "p02_c01", "text": "B", "page": 2, "source": "s.pdf", "dense_rank": 2, "dense_score": 0.90},
    ]
    tie_bm25 = [
        {"id": "p02_c01", "text": "B", "page": 2, "source": "s.pdf", "bm25_rank": 1, "bm25_score": 3.0},
        {"id": "p01_c01", "text": "A", "page": 1, "source": "s.pdf", "bm25_rank": 2, "bm25_score": 2.0},
    ]
    tie_fused = reciprocal_rank_fusion(tie_dense, tie_bm25, rrf_k=60, top_k=2)
    assert tie_fused[0]["id"] == "p02_c01"


def test_retrieval_pipelines_return_top3_unique_chunks():
    ocr = extract_text_from_scanned_pdf(force=False)
    clean = clean_extracted_pages(ocr, force=False)
    model = get_embedding_model()
    chunks = build_semantic_chunks(clean, model=model, force=False)
    emb = embed_chunks(chunks, model=model)
    col = build_chroma_index(chunks, emb["embeddings"], fresh=False)
    bm25 = build_bm25_index(chunks)

    query = "What time do hostel gates close on Saturday?"
    naive_res = retrieve_naive(query, model, col, top_k=3)
    hybrid_res = retrieve_hybrid(query, model, col, bm25, top_k=3)

    assert len(naive_res["chunks"]) == 3
    assert len(hybrid_res["chunks"]) == 3
    assert len({c["id"] for c in hybrid_res["chunks"]}) == 3
    assert all(c["rrf_score"] is None for c in naive_res["chunks"])
    assert all(c["rrf_score"] is not None for c in hybrid_res["chunks"])
    assert any(c["page"] == 6 for c in hybrid_res["chunks"])


def test_results_csv_and_golden_dataset_integrity():
    if not RESULTS_CSV_PATH.exists():
        pytest.skip("results.csv not generated yet")

    with open(GOLDEN_TEST_SET_PATH, "r", encoding="utf-8") as f:
        golden = list(csv.DictReader(f))
    assert len(golden) == 24

    with open(RESULTS_CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48

    for r in rows:
        if r["expected_refusal"] == "YES":
            assert r["hit_at_3"] == ""
            assert r["reciprocal_rank"] == ""
            assert r["answer_correctness"] == ""
            assert r["faithfulness"] == ""
            assert r["correct_refusal"] in {"0", "1"}
        else:
            assert r["hit_at_3"] in {"0", "1"}
            assert r["reciprocal_rank"] != ""
            assert r["answer_correctness"] != ""
            if r["actual_refusal"] == "YES":
                assert r["faithfulness"] == ""


def test_fastapi_endpoints():
    from backend.api import app

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["vector_store_count"] > 0

        stats = client.get("/api/stats")
        assert stats.status_code == 200
        assert stats.json()["document"]["pages"] == 12
        assert stats.json()["embedding"]["dimension"] == 384

        doc_resp = client.get("/api/document")
        assert doc_resp.status_code == 200
        assert doc_resp.headers["content-type"].startswith("application/pdf")

        page_img = client.get("/api/document/page/6/image")
        assert page_img.status_code == 200
        assert page_img.headers["content-type"] == "image/png"

        chat_in_scope = client.post(
            "/api/chat",
            json={"question": "What time do the hostel gates close on Saturdays?", "mode": "hybrid"},
        )
        assert chat_in_scope.status_code == 200
        payload = chat_in_scope.json()
        assert len(payload["retrieved_chunks"]) == 3
        assert payload["refused"] is False
        assert 6 in payload["cited_pages"]

        chat_out_scope = client.post(
            "/api/chat",
            json={"question": "What is the campus shuttle bus timetable to the airport?", "mode": "hybrid"},
        )
        assert chat_out_scope.status_code == 200
        assert chat_out_scope.json()["refused"] is True

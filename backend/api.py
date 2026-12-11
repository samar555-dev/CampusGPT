"""
api.py
Lightweight FastAPI backend for CampusGPT.

Endpoints:
- GET  /health
- GET  /api/stats
- POST /api/chat
- GET  /api/evaluation
- GET  /api/document
- GET  /api/document/page/{page_num}/image
- GET  /api/document/page/{page_num}/chunks
"""

import csv
import io
import json
import re
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import pymupdf as fitz

from backend.config import (
    CHROMA_COLLECTION_NAME,
    CHUNKS_PATH,
    CLEANED_TEXT_PATH,
    EMBEDDING_MODEL_NAME,
    EXPECTED_EMBEDDING_DIM,
    EXTRACTED_TEXT_PATH,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    RELEVANCE_THRESHOLD,
    RESULTS_CSV_PATH,
    RRF_K,
    SCANNED_PDF_PATH,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from backend.generation import generate_grounded_answer, get_active_llm_info
from backend.indexing import build_chroma_index, embed_chunks, get_embedding_model
from backend.ocr import extract_text_from_scanned_pdf
from backend.cleaning import clean_extracted_pages
from backend.chunking import build_semantic_chunks
from backend.retrieval import build_bm25_index, retrieve_hybrid, retrieve_naive


# Shared application state loaded once at startup
APP_STATE: dict = {}


def _load_or_build_state() -> dict:
    """Load existing indexed artifacts and models once, building only if missing."""
    model = get_embedding_model(EMBEDDING_MODEL_NAME)
    ocr_result = extract_text_from_scanned_pdf(force=False)
    clean_result = clean_extracted_pages(ocr_result, force=False)
    chunks = build_semantic_chunks(clean_result, model=model, force=False)
    embed_info = embed_chunks(chunks, model=model)
    collection = build_chroma_index(
        chunks=chunks,
        embeddings=embed_info["embeddings"],
        collection_name=CHROMA_COLLECTION_NAME,
        fresh=False,
    )
    bm25_index = build_bm25_index(chunks)
    return {
        "model": model,
        "ocr_result": ocr_result,
        "clean_result": clean_result,
        "chunks": chunks,
        "collection": collection,
        "bm25_index": bm25_index,
        "embed_time_seconds": round(embed_info["time_seconds"], 3),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    APP_STATE.update(_load_or_build_state())
    yield
    APP_STATE.clear()


app = FastAPI(
    title="CampusGPT API",
    description="Intelligent Student Handbook Assistant — Image-to-Text Hybrid RAG",
    version="1.0.0",
    lifespan=lifespan,
)

# Restrict CORS to local frontend development servers
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: str = Field(default="hybrid", pattern="^(hybrid|naive)$")


def _extract_page_titles(clean_result: dict) -> list[dict]:
    """Return short page summaries (page number + heading) for the PDF viewer."""
    items = []
    for p in clean_result.get("pages", []):
        first_line = p.get("text", "").splitlines()[0] if p.get("text") else f"Page {p['page']}"
        # Grab clean title prefix up to ~60 chars
        title_match = re.match(r"^(\d+\.\s+[A-Za-z &/\-]+)", first_line)
        title = title_match.group(1).strip() if title_match else first_line[:55].strip()
        items.append({"page": p["page"], "title": title, "chars": p["chars_after"]})
    return items


@app.get("/health")
def health_check():
    llm_info = get_active_llm_info()
    return {
        "status": "ok",
        "indexed_chunks": len(APP_STATE.get("chunks", [])),
        "vector_store_count": APP_STATE["collection"].count() if "collection" in APP_STATE else 0,
        "llm_provider": llm_info["provider"],
        "llm_model": llm_info["model"],
        "is_genuine_llm": llm_info["is_genuine_llm"],
    }


@app.get("/api/stats")
def get_stats():
    ocr = APP_STATE.get("ocr_result")
    clean = APP_STATE.get("clean_result")
    chunks = APP_STATE.get("chunks", [])
    collection = APP_STATE.get("collection")
    llm_info = get_active_llm_info()

    if not ocr and EXTRACTED_TEXT_PATH.exists():
        ocr = json.loads(EXTRACTED_TEXT_PATH.read_text(encoding="utf-8"))
    if not clean and CLEANED_TEXT_PATH.exists():
        clean = json.loads(CLEANED_TEXT_PATH.read_text(encoding="utf-8"))
    if not chunks and CHUNKS_PATH.exists():
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))

    lengths = [len(c["text"]) for c in chunks]
    return {
        "document": {
            "filename": SCANNED_PDF_PATH.name,
            "pages": ocr.get("pages_loaded", 0) if ocr else 0,
            "dpi": ocr.get("dpi", 300) if ocr else 300,
            "text_layer_chars": sum(p["text_layer_chars"] for p in ocr.get("pages", [])) if ocr else 0,
            "total_ocr_chars": ocr.get("total_characters", 0) if ocr else 0,
            "page_titles": _extract_page_titles(clean or {}),
        },
        "cleaning": {
            "chars_before": clean.get("chars_before", 0) if clean else 0,
            "chars_after": clean.get("chars_after", 0) if clean else 0,
            "counts": clean.get("counts", {}) if clean else {},
        },
        "chunking": {
            "method": "Semantic Chunking",
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "min_chars": MIN_CHUNK_CHARS,
            "max_chars": MAX_CHUNK_CHARS,
            "cross_page": False,
            "total_chunks": len(chunks),
            "min_length": min(lengths) if lengths else 0,
            "avg_length": round(sum(lengths) / len(lengths), 1) if lengths else 0,
            "max_length": max(lengths) if lengths else 0,
        },
        "embedding": {
            "model": EMBEDDING_MODEL_NAME,
            "dimension": EXPECTED_EMBEDDING_DIM,
            "vectors_created": len(chunks),
            "time_seconds": APP_STATE.get("embed_time_seconds", 0.0),
        },
        "vector_store": {
            "store": "ChromaDB",
            "collection": CHROMA_COLLECTION_NAME,
            "distance_metric": "cosine",
            "vectors_stored": collection.count() if collection else 0,
        },
        "retrieval": {
            "top_k": TOP_K,
            "rrf_k": RRF_K,
            "relevance_threshold": RELEVANCE_THRESHOLD,
        },
        "llm": llm_info,
    }


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    model = APP_STATE["model"]
    collection = APP_STATE["collection"]
    bm25_index = APP_STATE["bm25_index"]

    if req.mode == "naive":
        retrieval = retrieve_naive(question, model, collection, top_k=TOP_K)
    else:
        retrieval = retrieve_hybrid(question, model, collection, bm25_index, top_k=TOP_K)

    llm_info = get_active_llm_info()
    generation = generate_grounded_answer(
        question=question,
        retrieval_result=retrieval,
        relevance_threshold=RELEVANCE_THRESHOLD,
        llm_info=llm_info,
    )

    ret_time = float(retrieval["retrieval_time_seconds"])
    gen_time = float(generation["generation_time_seconds"])

    return {
        "question": question,
        "mode": req.mode,
        "answer": generation["answer"],
        "cited_pages": generation["cited_pages"],
        "refused": generation["refused"],
        "refusal_reason": generation["refusal_reason"],
        "max_dense_score": round(generation["max_dense_score"], 4),
        "relevance_threshold": generation["relevance_threshold"],
        "provider": generation["provider"],
        "model": generation["model"],
        "is_genuine_llm": llm_info["is_genuine_llm"],
        "retrieved_chunks": [
            {
                "rank": idx,
                "id": c["id"],
                "page": c["page"],
                "source": c["source"],
                "text": c["text"],
                "dense_rank": c["dense_rank"],
                "dense_score": round(float(c["dense_score"]), 4) if c["dense_score"] is not None else None,
                "bm25_rank": c["bm25_rank"],
                "bm25_score": round(float(c["bm25_score"]), 4) if c["bm25_score"] is not None else None,
                "rrf_score": round(float(c["rrf_score"]), 6) if c["rrf_score"] is not None else None,
            }
            for idx, c in enumerate(retrieval["chunks"], start=1)
        ],
        "timing": {
            "retrieval_seconds": round(ret_time, 4),
            "generation_seconds": round(gen_time, 4),
            "total_seconds": round(ret_time + gen_time, 4),
        },
    }


@app.get("/api/evaluation")
def get_evaluation():
    if not RESULTS_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="results.csv not found. Run `python main.py` first to generate evaluation results.",
        )

    rows = []
    with open(RESULTS_CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    summaries = {}
    for pipeline_label in ["Naive RAG", "Required (Hybrid)"]:
        p_rows = [r for r in rows if r["pipeline"] == pipeline_label]
        ans_rows = [r for r in p_rows if r["expected_refusal"] == "NO"]
        ref_rows = [r for r in p_rows if r["expected_refusal"] == "YES"]
        faith_rows = [r for r in ans_rows if r["faithfulness"] != ""]

        n_ans = len(ans_rows)
        n_ref = len(ref_rows)
        wrongful_refusals = sum(1 for r in ans_rows if r["actual_refusal"] == "YES")

        summaries[pipeline_label] = {
            "pipeline": pipeline_label,
            "answerable_count": n_ans,
            "unanswerable_count": n_ref,
            "hit_rate_at_3": round(sum(int(r["hit_at_3"]) for r in ans_rows) / n_ans, 4) if n_ans else 0.0,
            "mrr": round(sum(float(r["reciprocal_rank"]) for r in ans_rows) / n_ans, 4) if n_ans else 0.0,
            "answer_correctness": round(sum(float(r["answer_correctness"]) for r in ans_rows) / n_ans, 4) if n_ans else 0.0,
            "faithfulness": round(sum(float(r["faithfulness"]) for r in faith_rows) / len(faith_rows), 4) if faith_rows else 0.0,
            "refusal_rate": round(sum(int(r["correct_refusal"]) for r in ref_rows) / n_ref, 4) if n_ref else 0.0,
            "wrongful_refusals": wrongful_refusals,
            "avg_retrieval_time_seconds": round(sum(float(r["retrieval_time_seconds"]) for r in p_rows) / len(p_rows), 4) if p_rows else 0.0,
            "avg_generation_time_seconds": round(sum(float(r["generation_time_seconds"]) for r in p_rows) / len(p_rows), 4) if p_rows else 0.0,
            "avg_total_time_seconds": round(sum(float(r["total_time_seconds"]) for r in p_rows) / len(p_rows), 4) if p_rows else 0.0,
        }

    return {
        "summaries": summaries,
        "rows": rows,
        "total_questions": len({r["question_id"] for r in rows}),
    }


@app.get("/api/document")
def get_scanned_document():
    if not SCANNED_PDF_PATH.exists():
        raise HTTPException(status_code=404, detail="Scanned PDF not found.")
    return FileResponse(
        path=str(SCANNED_PDF_PATH),
        media_type="application/pdf",
        filename=SCANNED_PDF_PATH.name,
    )


@app.get("/api/document/page/{page_num}/image")
def get_scanned_page_image(page_num: int):
    if not SCANNED_PDF_PATH.exists():
        raise HTTPException(status_code=404, detail="Scanned PDF not found.")

    doc = fitz.open(str(SCANNED_PDF_PATH))
    try:
        if page_num < 1 or page_num > len(doc):
            raise HTTPException(status_code=404, detail=f"Page {page_num} out of range (1-{len(doc)}).")
        page = doc[page_num - 1]
        pix = page.get_pixmap(matrix=fitz.Matrix(150 / 72.0, 150 / 72.0), alpha=False)
        img_bytes = pix.tobytes("png")
    finally:
        doc.close()

    return Response(content=img_bytes, media_type="image/png")


@app.get("/api/document/page/{page_num}/chunks")
def get_page_chunks(page_num: int):
    chunks = APP_STATE.get("chunks", [])
    page_chunks = [c for c in chunks if int(c["page"]) == page_num]
    if not page_chunks and (page_num < 1 or page_num > 12):
        raise HTTPException(status_code=404, detail=f"Page {page_num} out of range.")
    return {"page": page_num, "chunks": page_chunks}

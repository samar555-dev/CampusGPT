"""
main.py
Single straightforward entry point for CampusGPT.

Usage:
  python main.py           Run complete Steps 0-8 demonstration (reuses cached OCR/chunks if present,
                           or builds fresh on first run) and save terminal_output.txt.
  python main.py --fresh   Force fresh OCR, text cleaning, semantic chunking, and ChromaDB rebuild.
  python main.py --chat    Start interactive instructor Q&A mode without rebuilding the index.
"""

import argparse
from datetime import datetime
import importlib.metadata
import platform
import sys
import time
import pytesseract

from backend.config import (
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    PROJECT_NAME,
    SCANNED_PDF_PATH,
    SIMILARITY_THRESHOLD,
    STUDENT_NAME,
    STUDENT_ROLL_NUMBER,
    TERMINAL_OUTPUT_PATH,
    TOP_K,
)
from backend.ocr import extract_text_from_scanned_pdf, print_step1_summary
from backend.cleaning import clean_extracted_pages, print_step2_summary
from backend.chunking import build_semantic_chunks, print_step3_summary
from backend.indexing import (
    build_chroma_index,
    embed_chunks,
    get_embedding_model,
    print_step4_summary,
    print_step5_summary,
)
from backend.retrieval import build_bm25_index, print_step6_summary, retrieve_hybrid, retrieve_naive
from backend.generation import (
    DEMO_QUESTIONS,
    generate_grounded_answer,
    get_active_llm_info,
    print_step7_summary,
)
from backend.evaluation import print_step8_summary, run_comparative_evaluation


class TeeStdout:
    """Write every line simultaneously to the live terminal and terminal_output.txt."""

    def __init__(self, file_handle, original_stdout):
        self.file_handle = file_handle
        self.original_stdout = original_stdout

    def write(self, data):
        self.original_stdout.write(data)
        self.file_handle.write(data)

    def flush(self):
        self.original_stdout.flush()
        self.file_handle.flush()


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def print_step0_run_info(llm_info: dict) -> None:
    """Print Step 0 run metadata and actual library/tool versions."""
    try:
        tess_version = str(pytesseract.get_tesseract_version())
    except Exception:
        tess_version = "unavailable"

    print("========== STEP 0: RUN INFO ==========")
    print(f"Student / Team Name: {STUDENT_NAME}")
    print(f"Roll Number: {STUDENT_ROLL_NUMBER}")
    print(f"Project Name: {PROJECT_NAME}")
    print(f"Input Document: {SCANNED_PDF_PATH.name}")
    print(f"Python Version: {platform.python_version()}")
    print(
        "Libraries: "
        f"pymupdf={_pkg_version('PyMuPDF')}, "
        f"pytesseract={_pkg_version('pytesseract')}, "
        f"Pillow={_pkg_version('pillow')}, "
        f"sentence-transformers={_pkg_version('sentence-transformers')}, "
        f"chromadb={_pkg_version('chromadb')}, "
        f"rank-bm25={_pkg_version('rank-bm25')}, "
        f"fastapi={_pkg_version('fastapi')}"
    )
    print(f"OCR Engine: Tesseract OCR {tess_version}")
    print(f"LLM Provider & Model: {llm_info['provider']} / {llm_info['model']}")
    print(f"Run Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


def prepare_pipeline(fresh: bool = False, quiet: bool = False):
    """Load/run Steps 1-5 and return (chunks, model, collection, bm25_index)."""
    model = get_embedding_model(EMBEDDING_MODEL_NAME)

    ocr_result = extract_text_from_scanned_pdf(force=fresh)
    if not quiet:
        print_step1_summary(ocr_result)

    clean_result = clean_extracted_pages(ocr_result, force=fresh)
    if not quiet:
        print_step2_summary(clean_result)

    chunks = build_semantic_chunks(
        clean_result,
        model=model,
        similarity_threshold=SIMILARITY_THRESHOLD,
        min_chunk_chars=MIN_CHUNK_CHARS,
        max_chunk_chars=MAX_CHUNK_CHARS,
        force=fresh,
    )
    if not quiet:
        print_step3_summary(chunks)

    embed_info = embed_chunks(chunks, model=model)
    if not quiet:
        print_step4_summary(embed_info)

    collection = build_chroma_index(
        chunks=chunks,
        embeddings=embed_info["embeddings"],
        collection_name=CHROMA_COLLECTION_NAME,
        fresh=fresh,
    )
    if not quiet:
        print_step5_summary(collection)

    bm25_index = build_bm25_index(chunks)
    return chunks, model, collection, bm25_index


def run_full_assignment(fresh: bool = False) -> None:
    """Execute Steps 0 through 8 and save complete live output to terminal_output.txt."""
    TERMINAL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TERMINAL_OUTPUT_PATH, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = TeeStdout(log_file, original_stdout)
        try:
            overall_start = time.perf_counter()
            llm_info = get_active_llm_info()
            print_step0_run_info(llm_info)

            if not llm_info["is_genuine_llm"]:
                print(
                    "[NOTE] No genuine LLM API or local Ollama model detected. "
                    "Using explicitly labelled Extractive Fallback.\n"
                )

            chunks, model, collection, bm25_index = prepare_pipeline(fresh=fresh, quiet=False)

            # Step 6: Demonstrate Hybrid Retrieval on a realistic student question
            demo_query = DEMO_QUESTIONS[1]["question"]
            hybrid_demo_ret = retrieve_hybrid(
                query=demo_query,
                model=model,
                collection=collection,
                bm25_index=bm25_index,
                top_k=TOP_K,
            )
            print_step6_summary(hybrid_demo_ret)

            # Step 7: Answer 3 demonstration questions (direct, natural policy, out-of-scope)
            demo_outputs = []
            for item in DEMO_QUESTIONS:
                ret = retrieve_hybrid(
                    query=item["question"],
                    model=model,
                    collection=collection,
                    bm25_index=bm25_index,
                    top_k=TOP_K,
                )
                ans = generate_grounded_answer(
                    question=item["question"],
                    retrieval_result=ret,
                    llm_info=llm_info,
                )
                chunk_pages = [(c["id"], c["page"]) for c in ret["chunks"]]
                demo_outputs.append(
                    {
                        "label": item["label"],
                        "response": ans,
                        "chunk_pages": chunk_pages,
                    }
                )
            print_step7_summary(demo_outputs)

            # Step 8: Comparative evaluation of Naive RAG vs Required Hybrid RAG
            eval_result = run_comparative_evaluation(
                chunks=chunks,
                model=model,
                collection=collection,
                bm25_index=bm25_index,
                top_k=TOP_K,
            )
            total_elapsed = time.perf_counter() - overall_start
            print_step8_summary(eval_result, total_elapsed)
        finally:
            sys.stdout = original_stdout


def run_interactive_chat() -> None:
    """Interactive mode for instructor demonstration without rebuilding the index."""
    llm_info = get_active_llm_info()
    print(f"\n=== CampusGPT Interactive Mode ({llm_info['provider']} / {llm_info['model']}) ===")
    print("Loading existing index...")
    chunks, model, collection, bm25_index = prepare_pipeline(fresh=False, quiet=True)
    print(f"Ready! Indexed {len(chunks)} chunks in ChromaDB collection '{collection.name}'.")
    print("Commands: '/mode hybrid', '/mode naive', or 'exit' to quit.\n")

    mode = "hybrid"
    while True:
        try:
            user_input = input(f"[{mode.upper()}] Ask a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting CampusGPT chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if user_input.lower() == "/mode hybrid":
            mode = "hybrid"
            print("Switched retrieval mode to HYBRID (BM25 + Dense + RRF).")
            continue
        if user_input.lower() == "/mode naive":
            mode = "naive"
            print("Switched retrieval mode to NAIVE (Dense only).")
            continue

        if mode == "naive":
            ret = retrieve_naive(user_input, model, collection, top_k=TOP_K)
        else:
            ret = retrieve_hybrid(user_input, model, collection, bm25_index, top_k=TOP_K)

        ans = generate_grounded_answer(user_input, ret, llm_info=llm_info)

        print("\nAnswer:", ans["answer"])
        print("Refused:", "YES" if ans["refused"] else "NO")
        print(f"Relevance Score: {ans['max_dense_score']:.4f} (threshold {ans['relevance_threshold']:.2f})")
        print("Retrieved Chunks:")
        for idx, c in enumerate(ret["chunks"], start=1):
            print(
                f"  #{idx} {c['id']} (Page {c['page']}) | "
                f"dense_rank={c['dense_rank']}, bm25_rank={c['bm25_rank']}, "
                f"rrf={c['rrf_score'] if c['rrf_score'] is not None else '-'}"
            )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="CampusGPT — Image-to-Text RAG Assignment")
    parser.add_argument("--fresh", action="store_true", help="Force fresh OCR, chunking, and index rebuild")
    parser.add_argument("--chat", action="store_true", help="Run interactive instructor Q&A mode")
    args = parser.parse_args()

    if args.chat:
        run_interactive_chat()
    else:
        run_full_assignment(fresh=args.fresh)


if __name__ == "__main__":
    main()

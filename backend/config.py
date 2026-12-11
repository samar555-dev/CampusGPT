"""
config.py
Central configuration for CampusGPT.
Reads optional overrides from .env without hardcoding secrets or personal data.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma_db"

# Load .env if present (never committed to Git)
load_dotenv(PROJECT_ROOT / ".env")

# Input scanned PDF (ONLY the image-based scanned PDF is used by the RAG pipeline)
SCANNED_PDF_PATH = DATA_DIR / "student_handbook_scanned.pdf"
EXTRACTED_TEXT_PATH = STORAGE_DIR / "extracted_text.json"
CLEANED_TEXT_PATH = STORAGE_DIR / "cleaned_text.json"
CHUNKS_PATH = STORAGE_DIR / "chunks.json"

# Evaluation files
GOLDEN_TEST_SET_PATH = PROJECT_ROOT / "golden_test_set.csv"
RESULTS_CSV_PATH = PROJECT_ROOT / "results.csv"
TERMINAL_OUTPUT_PATH = PROJECT_ROOT / "terminal_output.txt"

# Academic run metadata (configurable placeholders by default)
STUDENT_NAME = os.getenv("STUDENT_NAME", "<STUDENT_NAME>")
STUDENT_ROLL_NUMBER = os.getenv("STUDENT_ROLL_NUMBER", "<ROLL_NUMBER>")
PROJECT_NAME = "CampusGPT — Intelligent Student Handbook Assistant"

# OCR settings
OCR_DPI = 300
OCR_LANG = "eng"

# Semantic chunking parameters (initial guide values)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIM = 384
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))
MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", "120"))
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "700"))

# ChromaDB & retrieval parameters
CHROMA_COLLECTION_NAME = "student_handbook"
TOP_K = int(os.getenv("TOP_K", "3"))
RRF_K = int(os.getenv("RRF_K", "60"))
CANDIDATE_POOL_SIZE = 20

# Grounded generation & refusal configuration
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.30"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

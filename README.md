# CampusGPT — Intelligent Student Handbook Assistant

> **Your campus knowledge, one question away.**

**CampusGPT** is an Image-to-Text Retrieval-Augmented Generation (RAG) academic project built for the first-year AI Engineering assignment: **RAG Assignment — Image-to-Text Pipeline**. It answers student questions over a 12-page university student handbook stored strictly as an **image-only scanned PDF** (zero embedded text layer), cites original PDF page numbers (`[Page X]`), exposes every retrieval step transparently, and refuses unsupported questions.

> **Academic Dataset Disclosure:** The student handbook used in this repository belongs to a fictional institution, **Greenfield Institute of Technology**, created synthetically for academic demonstration and evaluation. It does not represent real IIT or government policies.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing Phase (Once per Document)"]
        A["Scanned PDF<br/>(12 Pages, 0 Text Chars)"] --> B["Tesseract OCR<br/>(PyMuPDF 300 DPI + Pillow)"]
        B --> C["Text Cleaning<br/>(5 Explicit Steps)"]
        C --> D["Semantic Chunking<br/>(all-MiniLM-L6-v2, Cosine < 0.30)"]
        D --> E["SBERT Embeddings<br/>(384 Dimensions, Normalized)"]
        E --> F["ChromaDB Vector Store<br/>(Cosine Distance)"]
        D --> G["BM25Okapi Corpus<br/>(Identical Chunk IDs)"]
    end

    subgraph Query["Query Phase (Per Student Question)"]
        Q["Student Question"] --> H1["BM25 Keyword Search<br/>(Top 20)"]
        Q --> H2["Dense Vector Search<br/>(ChromaDB Top 20)"]
        H1 --> RRF["Reciprocal Rank Fusion<br/>(k=60 -> Top K=3)"]
        H2 --> RRF
        RRF --> Gate{"Relevance Check<br/>max cosine >= 0.30?"}
        Gate -- "No" --> Ref["Refusal: Not in Document"]
        Gate -- "Yes" --> LLM["Grounded LLM Generation<br/>(System Prompt + Temp 0.0)"]
        LLM --> Out["Grounded Answer + [Page X] Citations<br/>or Explicit Refusal"]
    end
```

---

## Pipeline Step-by-Step Explanation

### Step 0 — Run Information
Prints student/team placeholders (`<STUDENT_NAME>`, `<ROLL_NUMBER>`), Python version, actual installed library versions, Tesseract OCR version, active LLM provider/model, and run timestamp.

### Step 1 — Load & Extract (Image-to-Text OCR)
- Opens `data/student_handbook_scanned.pdf` (never `student_handbook_original.pdf`) via **PyMuPDF**.
- Verifies `text_layer_chars == 0` and `images >= 1` on every page.
- Renders each page at **300 DPI**, applies simple Pillow grayscale + contrast enhancement (`1.3x`), and extracts text using **Tesseract OCR** (`pytesseract`), saving per-page metadata to `storage/extracted_text.json`.

### Step 2 — Text Cleaning (`backend/cleaning.py`)
Explicitly executes and counts all five mandatory operations while preserving page metadata:
1. **Whitespace Removal:** Normalizes spaces, tabs, and line wraps into clean prose paragraphs.
2. **Header and Footer Removal:** Strips repeating top/bottom document banners (`Greenfield Institute of Technology | Student Handbook 2026-2027` and footer disclaimer).
3. **Page Number Removal:** Strips visible `"Page X of 12"` strings from text while keeping `page` integer metadata.
4. **Duplicate Text Removal:** Removes non-content boilerplate paragraphs repeating verbatim across 3+ pages without touching unique policy rules.
5. **Text Normalization:** Unicode NFKC normalization, smart quotes/dashes to ASCII, ligatures, and spaced `"Rs ."` fixes.

### Step 3 — Semantic Chunking (`backend/chunking.py`)
Implements genuine semantic chunking directly in Python (no LangChain/LlamaIndex):
- Splits each page into sentences while protecting abbreviations (`Rs.`, `Ext.`) and decimals (`8.50`).
- Embeds sentences with `sentence-transformers/all-MiniLM-L6-v2` and calculates cosine similarity between neighboring sentences.
- Starts a new chunk when similarity drops below `0.30` (once `>= 120` chars) or when adding a sentence exceeds `700` chars.
- Never merges chunks across different pages (`cross_page=False`), ensuring deterministic IDs (`p01_c01`, `p06_c01`).

### Step 4 & Step 5 — Embeddings & ChromaDB (`backend/indexing.py`)
- Encodes all semantic chunks using `sentence-transformers/all-MiniLM-L6-v2` (verified `384` dimensions, L2 normalized).
- Persists chunks, metadata (`page`, `source`), and embeddings into **ChromaDB** (`storage/chroma_db/`, collection `student_handbook`) using **cosine distance**.

### Step 6 — Naive RAG vs Hybrid RAG (`backend/retrieval.py`)
- **Pipeline A (Naive RAG Baseline):** Embeds the query with SBERT, searches ChromaDB with cosine similarity only, and retrieves the top `K = 3` chunks.
- **Pipeline B (Required Hybrid RAG):**
  - **BM25 (`BM25Okapi`):** Lowercase alphanumeric keyword tokenization preserving numbers and policy terms.
  - **Dense Search:** Cosine similarity over ChromaDB (`1 - distance`).
  - **Reciprocal Rank Fusion (RRF):** Merges top-20 Dense and top-20 BM25 rankings explicitly using:
    $$\text{RRF\_score}(d) = \sum_{r \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
    Missing documents contribute `0.0`. Ties break deterministically by `(-rrf_score, -dense_score, chunk_id)`. Returns top `K = 3` unique chunks.

### Step 7 — Grounded LLM Generation & Refusal (`backend/generation.py`)
- Uses `temperature = 0.0` and an identical strict grounding prompt across both pipelines.
- Checks `max_dense_score >= 0.30` (never comparing raw RRF scores against cosine thresholds) and verifies that the LLM itself refuses if retrieved chunks lack the answer.
- Validates `[Page X]` citations so unretrieved pages are never cited.

### Step 8 — Comparative Evaluation (`backend/evaluation.py`)
Evaluates both pipelines on the exact same 24-question `golden_test_set.csv` (20 answerable questions across all 12 pages + 4 genuinely out-of-scope questions) using five mandatory metrics:
1. **Hit Rate @ 3:** Fraction of answerable questions with at least one relevant chunk (matched from `reference_evidence`, not page number alone) in Top 3.
2. **Mean Reciprocal Rank (MRR):** Average of `1 / first_relevant_rank` (`0` if not in Top 3) over answerable questions.
3. **Answer Correctness:** LLM-as-judge (`1.0` full, `0.5` partial, `0.0` wrong or wrongly refused) explicitly checking numbers and policy rules.
4. **Faithfulness:** LLM-as-judge verifying claims strictly against retrieved chunks (`N/A` if an answerable question was refused, excluded from denominator).
5. **Refusal Rate:** `Correct refusals / Total out-of-scope questions`, alongside wrongful refusal counts on in-scope questions.

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| PDF Processing | PyMuPDF (`pymupdf`) & ReportLab |
| OCR Engine | Tesseract OCR (`pytesseract`) + Pillow |
| Embeddings & Semantic Chunking | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) |
| Vector Database | ChromaDB (Cosine distance) |
| Keyword Search | `rank-bm25` (`BM25Okapi`) |
| Fusion | Explicit Reciprocal Rank Fusion (`k=60`, `Top K=3`) |
| LLM Generation & Judge | Local Ollama (`qwen2.5:3b`) / OpenAI / Gemini configurable via `.env` |
| Backend API | FastAPI + Uvicorn |
| Frontend | React + TypeScript + Vite + Tailwind CSS + Recharts + Framer Motion |

---

## Project Structure

```
CampusGPT/
├── data/
│   ├── student_handbook_original.pdf
│   └── student_handbook_scanned.pdf
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── ocr.py
│   ├── cleaning.py
│   ├── chunking.py
│   ├── indexing.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── evaluation.py
│   └── api.py
├── frontend/
│   └── src/
├── scripts/
│   ├── generate_handbook.py
│   └── prepare_submission.py
├── storage/
│   ├── extracted_text.json
│   ├── cleaned_text.json
│   ├── chunks.json
│   └── chroma_db/
├── tests/
│   └── test_pipeline.py
├── submission/
│   └── ...
├── main.py
├── golden_test_set.csv
├── results.csv
├── terminal_output.txt
├── requirements.txt
├── VIVA_GUIDE.md
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup & Reproduction Instructions

### 1. Prerequisites
- **Python 3.12** (recommended for ML/ChromaDB wheel compatibility)
- **Node.js >= 20** and **npm**
- **Tesseract OCR**
  - macOS: `brew install tesseract`
  - Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
- **Local LLM (Ollama) or Cloud API Key**
  - macOS: `brew install ollama && ollama serve` then `ollama pull qwen2.5:3b`

### 2. Python Virtual Environment & Dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Configuration
```bash
cp .env.example .env
# Edit .env to set STUDENT_NAME, STUDENT_ROLL_NUMBER, and LLM_PROVIDER
# Default uses local Ollama (qwen2.5:3b). Optionally set OPENAI_API_KEY or GEMINI_API_KEY.
```

### 4. Generate Synthetic 12-Page Scanned PDF
```bash
python scripts/generate_handbook.py
```

### 5. Run Complete Assignment Pipeline (Steps 0–8)
```bash
# Fresh rebuild (runs OCR, cleaning, semantic chunking, ChromaDB, demos, and evaluation)
python main.py --fresh

# Interactive instructor Q&A mode (reuses existing index)
python main.py --chat
```
Complete live output is automatically logged to `terminal_output.txt` and per-question evaluation metrics to `results.csv`.

### 6. Start FastAPI Backend & React Frontend
```bash
# Terminal 1 — Backend API
.venv/bin/uvicorn backend.api:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend Dev Server
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5173` in your browser.

### 7. Run Automated Tests
```bash
.venv/bin/pytest -v
```

---

## Actual Measured Evaluation Results (`K = 3`, 24 Questions)

Measured directly from `python main.py --fresh` using `sentence-transformers/all-MiniLM-L6-v2` (384 dims), `BM25Okapi` + `ChromaDB` (cosine), explicit `RRF (k=60)`, and `ollama / qwen2.5:3b` (`temperature = 0.0`):

| Pipeline | Hit Rate @ 3 | MRR | Answer Correctness | Faithfulness | Refusal Rate (4 OOS) | Wrongful Refusals (20 In-Scope) | Avg Latency (Ret / Gen) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Naive RAG (Dense Only)** | `1.0000` | `0.9000` | `0.7500` | `1.0000` | `1.0000` | `0 / 20 (0.0%)` | `2.763s` (`0.0653s` / `2.698s`) |
| **Required (Hybrid: BM25 + Dense + RRF)** | `1.0000` | `0.9250` | `0.8000` | `0.9750` | `1.0000` | `0 / 20 (0.0%)` | `2.736s` (`0.0807s` / `2.656s`) |

### Example Grounded Answers & Refusal Behavior (Step 7)
1. **Direct Factual (`Q1`):** *"What time do the hostel gates close on Saturdays?"*
   - **Answer:** *"The hostel gates close at 11:30 PM on Saturdays [Page 6]."* (`Refused: NO`, cosine `0.8290`)
2. **Policy / Scenario (`Q2`):** *"I am going home for a week. Can I receive a refund for unused meals?"*
   - **Answer:** *"Yes, you can receive a refund for unused meals. You must submit an application for the mess rebate on the Mess Portal at least 48 hours before the start of your absence. The rebate is calculated at Rs. 140 per day, up to a maximum of 30 rebate days per semester [Page 7]."* (`Refused: NO`, cosine `0.4624`)
3. **Out of Scope (`Q3`):** *"What is the university's placement record and highest salary package?"*
   - **Answer:** *"I couldn't find this in the document."* (`Refused: YES`, cosine `0.4193` passed initial gate, refused cleanly by grounded LLM check)

_Frontend UI accessibility (system-aware color scheme override, keyboard-navigable tabs, and container-responsive tables) follows **Modern Web Guidance** patterns._

## Terminal Screenshots & Submission Deliverables
- Sequential macOS Terminal screenshots covering Steps 0–8 are saved in `submission/screenshots/`:
  - `01_step0_step1_ocr.png`
  - `02_step2_cleaning.png`
  - `03_step3_to_step6_retrieval.png`
  - `04_step7_answers_refusals.png`
  - `05_step8_eval_naive.png`
  - `06_step8_eval_hybrid_summary.png`
- Compiled A4 submission reports (`submission/Terminal_Output_Report.pdf` and `submission/Terminal_Output_Report.docx`) include the cover page, architecture overview, sequential terminal screenshots, evaluation table, and GitHub link (`https://github.com/samar555-dev/CampusGPT`).

---

## Known Limitations
1. The synthetic handbook is clean-printed at 300 DPI; heavily skewed or handwritten scans would need deskewing and layout segmentation.
2. Cosine relevance gating (`0.30`) is an initial heuristic; queries sharing generic university terms with the handbook rely on the secondary LLM grounding check to refuse.
3. Local 3B LLM execution prioritizes zero-cost privacy and offline reproducibility over cloud API speed.

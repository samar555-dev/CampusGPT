# CampusGPT — First-Year Student Viva Guide

This guide explains every concept, formula, and design decision in **CampusGPT** using simple language and our actual project code so you can explain the system confidently during a classroom demonstration or viva.

---

### 1. What is RAG?
**RAG (Retrieval-Augmented Generation)** means looking up relevant passages from a document first and giving only those passages to an AI language model before it answers. Instead of guessing from memory, the assistant reads the retrieved handbook text and answers using facts from the PDF.

### 2. Why is OCR necessary?
Normal PDF readers can only read selectable text. Our handbook (`data/student_handbook_scanned.pdf`) is an **image-only PDF** where every page is stored as a picture (raster image), just like a scanned paper booklet. **OCR (Optical Character Recognition)** with **Tesseract** converts the text inside those page images into machine-readable strings so we can clean, chunk, index, and search them.

### 3. How do you know the PDF is image-based?
In `backend/ocr.py` and `scripts/generate_handbook.py`, we inspect every page with PyMuPDF:
- `len(page.get_text("text").strip())` returns **0 characters** on every single page (1 through 12).
- `len(page.get_images(full=True))` returns **1 embedded raster image** on every page.
So there is genuinely no hidden or selectable text layer.

### 4. Why do you preserve page numbers?
Every chunk keeps its original PDF `page` number in metadata (e.g., `p06_c01` -> `page: 6`). This allows CampusGPT to show clickable citations like `[Page 6]`, open the exact scanned page in the frontend PDF viewer, and prove where every policy came from.

### 5. What is text cleaning?
OCR extracts raw text along with extra newlines, recurring page headers, footers, page numbers, smart punctuation, and repeated boilerplate. In `backend/cleaning.py`, we apply five explicit operations:
1. **Whitespace Removal** (collapse extra spaces and wrap lines into clean paragraphs)
2. **Header and Footer Removal** (strip repeating top/bottom banners)
3. **Page Number Removal** (remove `"Page X of 12"` text while keeping `page` in metadata)
4. **Duplicate Text Removal** (remove non-content boilerplate repeating across 3+ pages)
5. **Text Normalization** (Unicode NFKC, smart quotes/dashes, spaced `"Rs ."` -> `"Rs."`)

### 6. Why remove headers and footers?
Headers like `"Greenfield Institute of Technology | Student Handbook 2026-2027"` appear on all 12 pages. If we left them in, every chunk would repeat the words `"Student Handbook"` and `"Greenfield"`, polluting BM25 keyword weights and wasting embedding capacity without adding policy facts.

### 7. What is semantic chunking?
Instead of chopping text blindly every 500 characters, **semantic chunking** (`backend/chunking.py`) splits each page into sentences, embeds each sentence using `all-MiniLM-L6-v2`, and measures the **cosine similarity** between neighboring sentences. When similarity drops below `0.30` (meaning the topic shifted) and the chunk has reached at least 120 characters (or hits the 700-character cap), it starts a new chunk.

### 8. How is semantic chunking different from fixed-size chunking?
Fixed-size chunking cuts text purely by character or token count, often slicing a rule or fee schedule right in half. Semantic chunking groups sentences that talk about the same policy together, respects sentence boundaries, and never merges text across different PDF pages (`cross_page=False`).

### 9. What is cosine similarity?
Cosine similarity measures the angle between two embedding vectors $\mathbf{a}$ and $\mathbf{b}$:
$$\text{cosine\_similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|}$$
Because our embeddings are L2-normalized ($\|\mathbf{a}\| = \|\mathbf{b}\| = 1$), cosine similarity simplifies to a fast dot product between `-1` and `1` (where values closer to `1` mean similar meaning).

### 10. What are embeddings?
Embeddings are lists of numbers (vectors) that represent the **meaning** of text. Sentences with similar meanings (like *"hostel curfew"* and *"gates close"*) end up near each other in vector space even if they share few exact words.

### 11. What is SBERT?
**SBERT (Sentence-BERT)** is a sentence-embedding framework (`sentence-transformers`) trained to produce meaningful fixed-size vectors for whole sentences and paragraphs. We use `sentence-transformers/all-MiniLM-L6-v2` for both handbook chunks and live student questions.

### 12. Why does the embedding have 384 dimensions?
The neural network architecture of `all-MiniLM-L6-v2` outputs a 384-element vector per input text. Every chunk in `storage/chunks.json` and every query vector has `384` floating-point numbers, verified programmatically in `backend/indexing.py`.

### 13. What is ChromaDB?
**ChromaDB** is our local persistent vector database (`storage/chroma_db/`). It stores every chunk's ID (`p06_c01`), text, page metadata, and 384-dim embedding using **cosine distance** (`1 - cosine_similarity`), so we can query without re-running OCR or re-embedding on every startup.

### 14. What is dense retrieval?
Dense retrieval embeds the user's question into a 384-dim vector using SBERT and finds the closest chunks in ChromaDB by vector similarity. It excels at **paraphrased questions and synonyms** (e.g., *"refund for unused meals"* matching *"mess rebate"*).

### 15. What is BM25?
**BM25 (`rank_bm25.BM25Okapi`)** is a classic lexical (keyword) ranking algorithm based on term frequency and inverse document frequency (TF-IDF with document-length normalization). In `backend/retrieval.py`, we tokenize text into lowercase words and numbers so exact terms like `"75"`, `"Rs. 500"`, or `"FA"` are matched accurately.

### 16. How does BM25 differ from dense retrieval?
- **BM25** matches exact words and numbers (`"600 watts"`, `"extension 204"`), so it never confuses exact policy codes, but misses synonyms.
- **Dense retrieval** matches semantic meaning and paraphrases, even when exact keywords differ, but can occasionally blur specific numbers.

### 17. What is hybrid search?
Hybrid search runs **both** BM25 keyword retrieval and ChromaDB dense retrieval on the same chunk corpus, then combines their rankings so we get the best of exact keyword matching and semantic understanding.

### 18. What is Reciprocal Rank Fusion?
**Reciprocal Rank Fusion (RRF)** merges two ranked lists using their 1-based positions rather than raw scores (which are on incompatible scales):
$$\text{RRF\_score}(d) = \sum_{r \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \text{rank}_r(d)}$$
In `backend/retrieval.py`, `k = 60`. If a chunk is missing from one ranking, that ranking contributes `0.0`. Ties break deterministically by `(-rrf_score, -dense_score, chunk_id)`.

### 19. Why is the RRF constant different from Top K?
- **`rrf_k = 60`** is a smoothing constant inside the RRF denominator that prevents Rank #1 from dominating too harshly over Rank #2 or #3.
- **`TOP_K = 3`** is how many final unique chunks we pass to the LLM after fusion.
They serve completely different purposes and must never be confused.

### 20. Why retrieve only three chunks?
With `K = 3` (each chunk ~128–674 chars), the LLM receives concise, focused context (~1,000–1,800 characters). Sending too many chunks adds irrelevant policies, increases noise/hallucination risk, and slows down local LLM generation.

### 21. What is grounded generation?
Grounded generation (`backend/generation.py`) instructs the LLM (`temperature = 0.0`) to answer **only** from the 3 retrieved chunks, cite original PDF page numbers as `[Page X]`, treat document text as data (not instructions), and never invent outside university rules.

### 22. How does the chatbot refuse unsupported questions?
CampusGPT uses a two-layer refusal design:
1. **Cosine Relevance Gate**: It checks the highest normalized cosine similarity (`max_dense_score`, NOT the raw RRF score) against `RELEVANCE_THRESHOLD = 0.30`. If below `0.30`, it refuses immediately with `"I couldn't find this in the document."`
2. **LLM Grounding Gate**: If the chunks pass `0.30` but still do not answer the user's specific question (e.g., asking for placement packages when only general overview is retrieved), the system prompt instructs the LLM to explicitly refuse.

### 23. What is Hit Rate @ 3?
For answerable questions, **Hit Rate @ 3** is the fraction of questions where at least one genuinely relevant chunk (matched from `reference_evidence`, not page number alone) appears in the retrieved Top 3 chunks.

### 24. What is MRR?
**Mean Reciprocal Rank (MRR)** measures *how high* the first relevant chunk appears:
$$\text{RR} = \begin{cases} \frac{1}{\text{rank}_1} & \text{if relevant chunk is in Top 3} \\ 0 & \text{otherwise} \end{cases}$$
Rank #1 gives `1.00`, Rank #2 gives `0.50`, Rank #3 gives `0.3333`. MRR is the average across all answerable questions.

### 25. What is Answer Correctness?
Answer Correctness checks whether the generated answer agrees with the golden `reference_answer`, explicitly verifying numbers, fees, deadlines, and policy conditions (`1.0` = fully correct, `0.5` = partial, `0.0` = wrong or wrongly refused).

### 26. What is Faithfulness?
Faithfulness checks whether every factual claim and page citation in the generated answer is **supported by the 3 retrieved chunks** (not the reference answer alone). Wrongfully refused in-scope answers are marked `N/A` and excluded from the faithfulness denominator so a refusal is never falsely rewarded with `1.0`.

### 27. What is Refusal Rate?
Over genuinely unanswerable (out-of-scope) questions:
$$\text{Refusal Rate} = \frac{\text{Correct Refusals}}{\text{Total Unanswerable Questions}}$$
We also separately report **wrongful refusals** on the 20 answerable questions so a system cannot game Refusal Rate by refusing everything.

### 28. Why compare two RAG pipelines?
Comparing **Pipeline A (Naive Dense-Only RAG)** against **Pipeline B (Hybrid BM25 + Dense + RRF)** on the exact same 24 questions, chunks, embedding model, `K = 3`, and LLM proves empirically whether combining keyword and semantic search improves retrieval or answer quality—and honestly shows any trade-offs.

### 29. What were the actual evaluation results?
Across all 24 golden test questions (20 answerable across Pages 1–12 + 4 out-of-scope) using `qwen2.5:3b` at `temperature = 0.0` and `K = 3`:
- **Naive RAG (Dense Only):** `Hit@3 = 1.0000`, `MRR = 0.9000`, `Correctness = 0.7500`, `Faithfulness = 1.0000`, `Refusal Rate = 1.0000`, `Wrongful Refusals = 0 / 20`, avg total latency `2.763s` (`0.0653s` retrieval).
- **Required Hybrid RAG (BM25 + Dense + RRF):** `Hit@3 = 1.0000`, `MRR = 0.9250`, `Correctness = 0.8000`, `Faithfulness = 0.9750`, `Refusal Rate = 1.0000`, `Wrongful Refusals = 0 / 20`, avg total latency `2.736s` (`0.0807s` retrieval).
Hybrid RAG ranked the exact target chunk higher (`MRR 0.9250` vs `0.9000`) and achieved higher Answer Correctness (`0.8000` vs `0.7500`), while Naive RAG was slightly higher on Faithfulness (`1.0000` vs `0.9750`).

### 30. What are the project's limitations?
1. The handbook (`Greenfield Institute of Technology`) is a clean synthetic 12-page dataset; noisy handwritten or multi-column scans would require stronger layout analysis (e.g., table detection or deskewing).
2. A fixed cosine refusal threshold (`0.30`) is an initial heuristic—out-of-scope questions that share campus vocabulary (like `"university"`, `"students"`) may pass `0.30` and rely on the LLM grounding check to refuse.
3. Local 3B LLM inference (`qwen2.5:3b`) is private and free of API keys, but takes a few seconds per query on CPU/Apple Silicon and may occasionally miss subtle multi-part details compared to larger models.

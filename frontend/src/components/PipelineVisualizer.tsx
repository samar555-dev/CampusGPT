import { useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Cpu,
  Database,
  FileImage,
  Filter,
  GitMerge,
  ScanText,
  Scissors,
} from "lucide-react";
import type { StatsResponse } from "../types";

interface PipelineVisualizerProps {
  stats: StatsResponse | null;
}

export function PipelineVisualizer({ stats }: PipelineVisualizerProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);

  const stages = [
    {
      id: "pdf",
      title: "Scanned PDF",
      subtitle: "Image-only input",
      icon: FileImage,
      metric: stats ? `${stats.document.pages} pages · ${stats.document.dpi} DPI` : "Loading...",
      details: [
        `File: ${stats?.document.filename ?? "student_handbook_scanned.pdf"}`,
        `Embedded text-layer chars: ${stats?.document.text_layer_chars ?? 0} (verified zero text)`,
        "Every page is stored strictly as a raster image with no embedded OCR layer.",
      ],
    },
    {
      id: "ocr",
      title: "Tesseract OCR",
      subtitle: "Image → Raw text",
      icon: ScanText,
      metric: stats ? `${stats.document.total_ocr_chars.toLocaleString()} chars` : "Loading...",
      details: [
        "PyMuPDF renders each page independently at 300 DPI.",
        "Pillow applies grayscale conversion + 1.3x contrast enhancement.",
        "pytesseract extracts text page-by-page while preserving page metadata.",
      ],
    },
    {
      id: "clean",
      title: "Text Cleaning",
      subtitle: "5 explicit steps",
      icon: Filter,
      metric: stats
        ? `${stats.cleaning.chars_before.toLocaleString()} → ${stats.cleaning.chars_after.toLocaleString()} chars`
        : "Loading...",
      details: [
        `Whitespace Removal: ${stats?.cleaning.counts["Whitespace Removal"] ?? 0} ops`,
        `Header & Footer Removal: ${stats?.cleaning.counts["Header and Footer Removal"] ?? 0} removed`,
        `Page Number Removal: ${stats?.cleaning.counts["Page Number Removal"] ?? 0} removed (metadata kept)`,
        `Duplicate Boilerplate Removal: ${stats?.cleaning.counts["Duplicate Text Removal"] ?? 0} blocks`,
        `Text Normalization: ${stats?.cleaning.counts["Text Normalization"] ?? 0} fixes`,
      ],
    },
    {
      id: "chunk",
      title: "Semantic Chunking",
      subtitle: "Cosine boundary split",
      icon: Scissors,
      metric: stats ? `${stats.chunking.total_chunks} chunks` : "Loading...",
      details: [
        `Similarity threshold: ${stats?.chunking.similarity_threshold ?? 0.3}`,
        `Bounds: min ${stats?.chunking.min_chars ?? 120} | max ${stats?.chunking.max_chars ?? 700} chars`,
        `Measured chunk length: min ${stats?.chunking.min_length ?? "-"}, avg ${stats?.chunking.avg_length ?? "-"}, max ${stats?.chunking.max_length ?? "-"}`,
        "Cross-page merging disabled so every chunk maps cleanly to one PDF page.",
      ],
    },
    {
      id: "sbert",
      title: "SBERT Embeddings",
      subtitle: "all-MiniLM-L6-v2",
      icon: Cpu,
      metric: stats ? `${stats.embedding.dimension}-dim · ${stats.embedding.time_seconds}s` : "Loading...",
      details: [
        `Model: ${stats?.embedding.model ?? "sentence-transformers/all-MiniLM-L6-v2"}`,
        `Vectors created: ${stats?.embedding.vectors_created ?? 0} (L2 normalized)`,
        "The exact same loaded model encodes both handbook chunks and live user queries.",
      ],
    },
    {
      id: "chroma",
      title: "ChromaDB Store",
      subtitle: "Cosine vector index",
      icon: Database,
      metric: stats ? `${stats.vector_store.vectors_stored} vectors` : "Loading...",
      details: [
        `Collection: ${stats?.vector_store.collection ?? "student_handbook"}`,
        `Distance metric: ${stats?.vector_store.distance_metric ?? "cosine"}`,
        "Persistent local storage with deterministic chunk IDs matching the BM25 index.",
      ],
    },
    {
      id: "hybrid",
      title: "Hybrid Retrieval",
      subtitle: "BM25 + Dense + RRF",
      icon: GitMerge,
      metric: stats ? `RRF k=${stats.retrieval.rrf_k} · Top ${stats.retrieval.top_k}` : "Loading...",
      details: [
        "BM25Okapi captures exact keywords, fees, percentages, and rule numbers.",
        "ChromaDB dense search captures paraphrased meaning and synonyms.",
        "Reciprocal Rank Fusion: score(d) = Σ 1 / (60 + rank) merges top 20 candidates into Top 3.",
      ],
    },
    {
      id: "llm",
      title: "Grounded LLM",
      subtitle: "Strict context prompt",
      icon: BrainCircuit,
      metric: stats ? `${stats.llm.provider} · ${stats.llm.model}` : "Loading...",
      details: [
        `Relevance gate: max cosine similarity >= ${stats?.retrieval.relevance_threshold ?? 0.3} (never compares raw RRF)`,
        "System prompt forbids outside policy knowledge or unretrieved citations.",
        "Temperature set to 0.0 for reproducible, deterministic classroom demonstrations.",
      ],
    },
    {
      id: "answer",
      title: "Cited Answer / Refusal",
      subtitle: "Verified output",
      icon: CheckCircle2,
      metric: "Cited [Page X] or Refused",
      details: [
        "In-scope questions return concise grounded answers with verified [Page X] badges.",
        "Out-of-scope queries trigger an explicit refusal without hallucination.",
      ],
    },
  ];

  const active = stages[selectedIdx];
  const ActiveIcon = active.icon;

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
          <div>
            <h2 className="text-lg font-bold">End-to-End Image-to-Text RAG Architecture</h2>
            <p className="text-xs sm:text-sm text-[var(--text-secondary)]">
              Every stage below displays real measurements loaded from the active CampusGPT backend.
              Click any stage to inspect how it works.
            </p>
          </div>
          <span className="text-xs font-mono px-3 py-1 rounded-full bg-[var(--accent-soft)] text-[var(--accent-text)] font-semibold">
            Live Backend Measurements
          </span>
        </div>

        {/* Interactive Stage Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {stages.map((stage, idx) => {
            const Icon = stage.icon;
            const isSelected = idx === selectedIdx;
            return (
              <motion.button
                key={stage.id}
                type="button"
                whileHover={{ y: -2 }}
                onClick={() => setSelectedIdx(idx)}
                className={`text-left rounded-2xl border p-4 transition-all cursor-pointer relative ${
                  isSelected
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] shadow-sm"
                    : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/45 hover:border-[var(--border-strong)]"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div
                      className={`w-9 h-9 rounded-xl flex items-center justify-center ${
                        isSelected
                          ? "bg-[var(--accent)] text-white"
                          : "bg-[var(--bg-surface)] text-[var(--accent-text)] border border-[var(--border-subtle)]"
                      }`}
                    >
                      <Icon className="w-4 h-4" />
                    </div>
                    <div>
                      <div className="text-[11px] font-mono text-[var(--text-muted)]">
                        Stage {idx + 1}
                      </div>
                      <div className="text-sm font-bold">{stage.title}</div>
                    </div>
                  </div>
                  {idx < stages.length - 1 && (
                    <ArrowRight className="w-4 h-4 text-[var(--text-muted)] hidden lg:block" />
                  )}
                </div>

                <div className="mt-3 flex items-center justify-between text-xs">
                  <span className="text-[var(--text-secondary)]">{stage.subtitle}</span>
                  <span className="font-mono font-semibold text-[var(--accent-text)]">
                    {stage.metric}
                  </span>
                </div>
              </motion.button>
            );
          })}
        </div>
      </div>

      {/* Selected Stage Deep-Dive */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
        <div className="flex items-center gap-3 mb-3">
          <div
            className="w-10 h-10 rounded-xl flex items-center justify-center text-white"
            style={{ backgroundColor: "var(--accent)" }}
          >
            <ActiveIcon className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-base font-bold">
              Stage {selectedIdx + 1}: {active.title}
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">{active.subtitle}</p>
          </div>
        </div>
        <ul className="space-y-2 text-sm text-[var(--text-secondary)] list-disc pl-5">
          {active.details.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}

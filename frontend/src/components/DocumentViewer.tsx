import { useEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Download,
  FileImage,
  ScanText,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  fetchPageChunks,
  getScannedPageImageUrl,
  getScannedPdfDownloadUrl,
} from "../api";
import type { StatsResponse } from "../types";

interface DocumentViewerProps {
  stats: StatsResponse | null;
  selectedPage: number;
  highlightedChunkId?: string;
  onSelectPage: (page: number) => void;
}

export function DocumentViewer({
  stats,
  selectedPage,
  highlightedChunkId,
  onSelectPage,
}: DocumentViewerProps) {
  const totalPages = stats?.document.pages ?? 12;
  const pageTitles = stats?.document.page_titles ?? [];
  const [zoom, setZoom] = useState(100);
  const [chunks, setChunks] = useState<
    { id: string; text: string; page: number; char_length: number }[]
  >([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  useEffect(() => {
    let active = true;
    setLoadingChunks(true);
    fetchPageChunks(selectedPage)
      .then((res) => {
        if (active) setChunks(res.chunks);
      })
      .catch(() => {
        if (active) setChunks([]);
      })
      .finally(() => {
        if (active) setLoadingChunks(false);
      });
    return () => {
      active = false;
    };
  }, [selectedPage]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      {/* Page Index */}
      <aside className="lg:col-span-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3 flex flex-col">
        <div className="flex items-center justify-between px-2 pb-2.5 border-b border-[var(--border-subtle)]">
          <span className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
            Scanned Pages ({totalPages})
          </span>
          <a
            href={getScannedPdfDownloadUrl()}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--accent-text)] hover:underline"
          >
            <Download className="w-3.5 h-3.5" />
            PDF
          </a>
        </div>

        <div className="mt-2 space-y-1 overflow-y-auto max-h-[580px]">
          {Array.from({ length: totalPages }, (_, idx) => idx + 1).map((pageNum) => {
            const info = pageTitles.find((p) => p.page === pageNum);
            const active = pageNum === selectedPage;
            return (
              <button
                key={pageNum}
                type="button"
                onClick={() => onSelectPage(pageNum)}
                className={`w-full text-left rounded-xl px-3 py-2 text-xs transition-all cursor-pointer ${
                  active
                    ? "bg-[var(--accent-soft)] text-[var(--accent-text)] font-semibold border border-[var(--accent)]/30"
                    : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span>{info?.title || `Page ${pageNum}`}</span>
                  <span className="font-mono text-[10px] opacity-75">p.{pageNum}</span>
                </div>
              </button>
            );
          })}
        </div>
      </aside>

      {/* Scanned Image Canvas */}
      <section className="lg:col-span-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col overflow-hidden">
        <div className="flex items-center justify-between gap-2 px-4 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60">
          <div className="flex items-center gap-2">
            <FileImage className="w-4 h-4 text-[var(--accent-text)]" />
            <span className="text-xs sm:text-sm font-bold">
              Scanned Page {selectedPage} of {totalPages}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(70, z - 15))}
              className="p-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] cursor-pointer"
              aria-label="Zoom out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-xs px-1.5">{zoom}%</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(160, z + 15))}
              className="p-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] cursor-pointer"
              aria-label="Zoom in"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <div className="h-4 w-px bg-[var(--border-subtle)] mx-1" />
            <button
              type="button"
              disabled={selectedPage <= 1}
              onClick={() => onSelectPage(selectedPage - 1)}
              className="p-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] disabled:opacity-40 cursor-pointer"
              aria-label="Previous page"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={selectedPage >= totalPages}
              onClick={() => onSelectPage(selectedPage + 1)}
              className="p-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] disabled:opacity-40 cursor-pointer"
              aria-label="Next page"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto p-4 bg-[var(--bg-elevated)]/40 flex justify-center max-h-[600px]">
          <img
            src={getScannedPageImageUrl(selectedPage)}
            alt={`Scanned Student Handbook Page ${selectedPage}`}
            style={{ width: `${zoom}%`, maxWidth: "none" }}
            className="rounded-lg shadow-md border border-[var(--border-subtle)] bg-white h-fit"
          />
        </div>
      </section>

      {/* Side-by-side OCR Semantic Chunks for this Page */}
      <aside className="lg:col-span-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex flex-col max-h-[660px] overflow-y-auto">
        <div className="flex items-center gap-2 pb-3 border-b border-[var(--border-subtle)]">
          <ScanText className="w-4 h-4 text-[var(--accent-text)]" />
          <div>
            <h3 className="text-sm font-bold">OCR Chunks on Page {selectedPage}</h3>
            <p className="text-[11px] text-[var(--text-muted)]">
              Extracted via Tesseract OCR & segmented via SBERT semantic chunking
            </p>
          </div>
        </div>

        <div className="mt-3 space-y-2.5">
          {loadingChunks ? (
            <div className="text-xs text-[var(--text-muted)] py-6 text-center">
              Loading OCR chunks...
            </div>
          ) : (
            chunks.map((chunk) => {
              const isHighlighted = chunk.id === highlightedChunkId;
              return (
                <div
                  key={chunk.id}
                  className={`rounded-xl border p-3 text-xs space-y-1.5 transition-all ${
                    isHighlighted
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] shadow-xs"
                      : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/45"
                  }`}
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="font-bold text-[var(--accent-text)]">{chunk.id}</span>
                    <span className="text-[11px] text-[var(--text-muted)]">
                      {chunk.char_length} chars
                    </span>
                  </div>
                  <p className="text-[var(--text-primary)] leading-relaxed">{chunk.text}</p>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}

import { useEffect, useMemo, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  FileSearch,
  Layers,
  Loader2,
  MessageSquarePlus,
  PanelRightClose,
  PanelRightOpen,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import { sendChatQuery } from "../api";
import type {
  ChatMessage,
  ChatResponse,
  Conversation,
  RetrievalMode,
} from "../types";

interface ChatViewProps {
  onOpenCitation: (page: number, chunkId?: string) => void;
}

const STORAGE_KEY = "campusgpt_conversations_v1";

const SUGGESTED_QUESTIONS: { label: string; question: string; tag: string }[] = [
  {
    label: "Hostel Curfew",
    question: "What time do the hostel gates close on Saturdays?",
    tag: "Page 6 · Direct",
  },
  {
    label: "Mess Rebate",
    question: "I am going home for a week. Can I receive a refund for unused meals?",
    tag: "Page 7 · Policy",
  },
  {
    label: "Medical Attendance",
    question:
      "What is the minimum attendance with medical relaxation and deadline to submit certificates?",
    tag: "Page 3 · Numerical",
  },
  {
    label: "Out-of-Scope Test",
    question: "What is the university's placement record and highest salary package?",
    tag: "Refusal Check",
  },
];

function createEmptyConversation(): Conversation {
  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    createdAt: new Date().toISOString(),
    messages: [],
  };
}

export function ChatView({ onOpenCitation }: ChatViewProps) {
  const [conversations, setConversations] = useState<Conversation[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as Conversation[];
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // ignore
    }
    return [createEmptyConversation()];
  });

  const [activeId, setActiveId] = useState<string>(() => conversations[0]?.id ?? "");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [showInspector, setShowInspector] = useState(true);
  const [inspectedResponse, setInspectedResponse] = useState<ChatResponse | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations.slice(0, 20)));
    } catch {
      // ignore storage quota errors
    }
  }, [conversations]);

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeId) ?? conversations[0],
    [conversations, activeId]
  );

  // Sync inspector with latest assistant response in active conversation
  useEffect(() => {
    const msgs = activeConversation?.messages ?? [];
    const lastMeta = [...msgs].reverse().find((m) => m.role === "assistant" && m.meta)?.meta ?? null;
    setInspectedResponse(lastMeta);
  }, [activeConversation?.id, activeConversation?.messages.length]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeConversation?.messages.length, loading]);

  function handleNewConversation() {
    const fresh = createEmptyConversation();
    setConversations((prev) => [fresh, ...prev]);
    setActiveId(fresh.id);
    setInspectedResponse(null);
  }

  function handleDeleteConversation(id: string) {
    setConversations((prev) => {
      const filtered = prev.filter((c) => c.id !== id);
      if (filtered.length === 0) {
        const fresh = createEmptyConversation();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === activeId) {
        setActiveId(filtered[0].id);
      }
      return filtered;
    });
  }

  async function handleSubmit(questionText?: string) {
    const text = (questionText ?? input).trim();
    if (!text || loading || !activeConversation) return;

    const targetConvId = activeConversation.id;
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: text,
      timestamp: new Date().toISOString(),
    };

    setConversations((prev) =>
      prev.map((c) =>
        c.id === targetConvId
          ? {
              ...c,
              title: c.messages.length === 0 ? text.slice(0, 44) : c.title,
              messages: [...c.messages, userMsg],
            }
          : c
      )
    );
    if (!questionText) setInput("");
    setLoading(true);

    try {
      const data = await sendChatQuery(text, mode);
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.answer,
        timestamp: new Date().toISOString(),
        meta: data,
      };
      setConversations((prev) =>
        prev.map((c) =>
          c.id === targetConvId ? { ...c, messages: [...c.messages, assistantMsg] } : c
        )
      );
      setInspectedResponse(data);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to reach backend API.";
      const errorMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
        error: message,
      };
      setConversations((prev) =>
        prev.map((c) =>
          c.id === targetConvId ? { ...c, messages: [...c.messages, errorMsg] } : c
        )
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleCopy(msgId: string, content: string) {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(msgId);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // ignore clipboard errors
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 min-h-[calc(100vh-140px)]">
      {/* Left Sidebar: Chat History */}
      <aside className="lg:col-span-3 xl:col-span-2 flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3">
        <button
          type="button"
          onClick={handleNewConversation}
          className="flex items-center justify-center gap-2 w-full rounded-xl px-3 py-2.5 text-sm font-semibold text-white transition-all cursor-pointer shadow-sm"
          style={{ backgroundColor: "var(--accent)" }}
        >
          <MessageSquarePlus className="w-4 h-4" />
          New Conversation
        </button>

        <div className="mt-4 mb-2 px-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          History
        </div>

        <div className="flex-1 overflow-y-auto space-y-1 max-h-[260px] lg:max-h-[560px]">
          {conversations.map((conv) => {
            const isSelected = conv.id === activeConversation?.id;
            return (
              <div
                key={conv.id}
                className={`group flex items-center justify-between gap-1.5 rounded-xl px-2.5 py-2 text-sm transition-colors ${
                  isSelected
                    ? "bg-[var(--accent-soft)] text-[var(--accent-text)] font-medium"
                    : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
                }`}
              >
                <button
                  type="button"
                  onClick={() => setActiveId(conv.id)}
                  className="flex-1 text-left truncate cursor-pointer"
                  title={conv.title}
                >
                  {conv.title}
                </button>
                <button
                  type="button"
                  onClick={() => handleDeleteConversation(conv.id)}
                  aria-label={`Delete conversation ${conv.title}`}
                  className="opacity-0 group-hover:opacity-100 focus:opacity-100 p-1 rounded hover:text-red-500 transition-opacity cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      </aside>

      {/* Center: Main Chat Surface */}
      <section
        className={`${
          showInspector ? "lg:col-span-5 xl:col-span-6" : "lg:col-span-9 xl:col-span-10"
        } flex flex-col rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden`}
      >
        {/* Chat Controls Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Retrieval Pipeline:
            </span>
            <div
              className="inline-flex rounded-xl p-1 border border-[var(--border-subtle)] bg-[var(--bg-surface)]"
              role="group"
              aria-label="Retrieval mode selector"
            >
              <button
                type="button"
                onClick={() => setMode("hybrid")}
                className={`px-3 py-1 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                  mode === "hybrid"
                    ? "bg-[var(--accent)] text-white shadow-xs"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Hybrid RAG (BM25 + Dense + RRF)
              </button>
              <button
                type="button"
                onClick={() => setMode("naive")}
                className={`px-3 py-1 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                  mode === "naive"
                    ? "bg-[var(--indigo-accent)] text-white shadow-xs"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Naive RAG (Dense Only)
              </button>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowInspector((s) => !s)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            {showInspector ? (
              <>
                <PanelRightClose className="w-3.5 h-3.5" />
                Hide Inspector
              </>
            ) : (
              <>
                <PanelRightOpen className="w-3.5 h-3.5" />
                Retrieval Inspector
              </>
            )}
          </button>
        </div>

        {/* Messages Area */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-5 max-h-[540px]">
          {activeConversation?.messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center py-6 px-2">
              <div
                className="w-14 h-14 rounded-2xl flex items-center justify-center mb-4 shadow-sm"
                style={{ backgroundColor: "var(--accent-soft)", color: "var(--accent-text)" }}
              >
                <Sparkles className="w-7 h-7" />
              </div>
              <h2 className="text-xl font-bold tracking-tight">
                Ask CampusGPT Anything About the Handbook
              </h2>
              <p className="mt-1.5 text-sm text-[var(--text-secondary)] max-w-lg">
                Your campus knowledge, one question away. Every answer is retrieved from the
                12-page OCR-indexed scanned handbook of Greenfield Institute of Technology and
                grounded with page citations.
              </p>

              <div className="mt-6 grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-2xl text-left">
                {SUGGESTED_QUESTIONS.map((item) => (
                  <button
                    key={item.question}
                    type="button"
                    onClick={() => handleSubmit(item.question)}
                    className="group rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[var(--accent)] p-3.5 transition-all cursor-pointer"
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="text-xs font-semibold text-[var(--accent-text)]">
                        {item.label}
                      </span>
                      <span className="text-[11px] font-mono text-[var(--text-muted)]">
                        {item.tag}
                      </span>
                    </div>
                    <p className="text-xs sm:text-sm text-[var(--text-primary)] line-clamp-2">
                      {item.question}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <AnimatePresence initial={false}>
              {activeConversation?.messages.map((msg) => (
                <motion.div
                  key={msg.id}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.2 }}
                  className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  {msg.role === "user" ? (
                    <div
                      className="max-w-[85%] rounded-2xl rounded-br-md px-4 py-3 text-sm text-white shadow-xs"
                      style={{ backgroundColor: "var(--accent)" }}
                    >
                      {msg.content}
                    </div>
                  ) : msg.error ? (
                    <div className="max-w-[92%] rounded-2xl border border-red-400/40 bg-[var(--danger-soft)] p-4 text-sm text-[var(--danger-text)]">
                      <div className="flex items-center gap-2 font-semibold">
                        <AlertTriangle className="w-4 h-4" />
                        Backend Error
                      </div>
                      <p className="mt-1">{msg.error}</p>
                    </div>
                  ) : (
                    <div className="w-full max-w-[95%] rounded-2xl rounded-bl-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/55 p-4 space-y-3">
                      {/* Header metadata strip */}
                      {msg.meta && (
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                          <div className="flex items-center gap-2">
                            <span
                              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-semibold ${
                                msg.meta.refused
                                  ? "bg-[var(--amber-soft)] text-[var(--amber-text)]"
                                  : "bg-[var(--accent-soft)] text-[var(--accent-text)]"
                              }`}
                            >
                              {msg.meta.refused ? (
                                <>
                                  <AlertTriangle className="w-3 h-3" />
                                  Refused (Out of Scope)
                                </>
                              ) : (
                                <>
                                  <ShieldCheck className="w-3 h-3" />
                                  Grounded Answer
                                </>
                              )}
                            </span>
                            <span className="font-mono uppercase">{msg.meta.mode}</span>
                            <span>·</span>
                            <span className="font-mono">{msg.meta.timing.total_seconds.toFixed(2)}s</span>
                          </div>

                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => msg.meta && setInspectedResponse(msg.meta)}
                              className="px-2 py-1 rounded-lg hover:bg-[var(--bg-subtle)] text-[var(--text-secondary)] cursor-pointer"
                            >
                              Inspect
                            </button>
                            <button
                              type="button"
                              onClick={() => handleCopy(msg.id, msg.content)}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[var(--bg-subtle)] text-[var(--text-secondary)] cursor-pointer"
                              aria-label="Copy answer"
                            >
                              {copiedId === msg.id ? (
                                <>
                                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                                  Copied
                                </>
                              ) : (
                                <>
                                  <Copy className="w-3.5 h-3.5" />
                                  Copy
                                </>
                              )}
                            </button>
                          </div>
                        </div>
                      )}

                      {/* Answer body */}
                      {msg.meta?.refused ? (
                        <div className="rounded-xl border border-amber-500/30 bg-[var(--amber-soft)] p-3 text-sm text-[var(--amber-text)]">
                          <p className="font-medium">{msg.content}</p>
                          {msg.meta.refusal_reason && (
                            <p className="mt-1 text-xs opacity-90">
                              Reason: {msg.meta.refusal_reason}
                            </p>
                          )}
                        </div>
                      ) : (
                        <div className="prose prose-sm max-w-none text-[var(--text-primary)] leading-relaxed">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                        </div>
                      )}

                      {/* Citation Chips */}
                      {msg.meta && msg.meta.cited_pages.length > 0 && (
                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <span className="text-xs font-medium text-[var(--text-muted)]">
                            Cited Pages:
                          </span>
                          {msg.meta.cited_pages.map((page) => {
                            const matchingChunk = msg.meta?.retrieved_chunks.find(
                              (c) => c.page === page
                            );
                            return (
                              <button
                                key={page}
                                type="button"
                                onClick={() => onOpenCitation(page, matchingChunk?.id)}
                                className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold bg-[var(--accent-soft)] text-[var(--accent-text)] hover:brightness-95 transition-all cursor-pointer"
                              >
                                <BookOpen className="w-3 h-3" />
                                Page {page}
                              </button>
                            );
                          })}
                        </div>
                      )}

                      {/* Expandable Source Preview Cards */}
                      {msg.meta && msg.meta.retrieved_chunks.length > 0 && (
                        <div className="pt-1 border-t border-[var(--border-subtle)]">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedSources((prev) => ({
                                ...prev,
                                [msg.id]: !prev[msg.id],
                              }))
                            }
                            className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                          >
                            <Layers className="w-3.5 h-3.5" />
                            {expandedSources[msg.id] ? "Hide" : "View"} Top{" "}
                            {msg.meta.retrieved_chunks.length} Retrieved Chunks
                            {expandedSources[msg.id] ? (
                              <ChevronUp className="w-3.5 h-3.5" />
                            ) : (
                              <ChevronDown className="w-3.5 h-3.5" />
                            )}
                          </button>

                          {expandedSources[msg.id] && (
                            <div className="mt-2.5 grid grid-cols-1 gap-2">
                              {msg.meta.retrieved_chunks.map((chunk) => (
                                <div
                                  key={chunk.id}
                                  className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3 text-xs space-y-1.5"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="flex items-center gap-2 font-mono">
                                      <span className="font-bold text-[var(--accent-text)]">
                                        #{chunk.rank} {chunk.id}
                                      </span>
                                      <button
                                        type="button"
                                        onClick={() => onOpenCitation(chunk.page, chunk.id)}
                                        className="underline text-[var(--text-secondary)] hover:text-[var(--accent-text)] cursor-pointer"
                                      >
                                        Page {chunk.page}
                                      </button>
                                    </div>
                                    <div className="flex flex-wrap gap-2 font-mono text-[11px] text-[var(--text-muted)]">
                                      <span>cos={chunk.dense_score?.toFixed(3) ?? "-"}</span>
                                      {chunk.rrf_score !== null && (
                                        <span>rrf={chunk.rrf_score.toFixed(5)}</span>
                                      )}
                                    </div>
                                  </div>
                                  <p className="text-[var(--text-secondary)] leading-relaxed">
                                    {chunk.text}
                                  </p>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>
          )}

          {loading && (
            <div className="flex items-center gap-2.5 text-sm text-[var(--text-secondary)] px-3 py-2 rounded-xl bg-[var(--bg-elevated)] w-fit">
              <Loader2 className="w-4 h-4 animate-spin text-[var(--accent-text)]" />
              <span>
                Running {mode === "hybrid" ? "BM25 + Dense + RRF" : "Dense Vector"} retrieval &
                grounded LLM generation...
              </span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSubmit();
          }}
          className="p-3 sm:p-4 border-t border-[var(--border-subtle)] bg-[var(--bg-surface)]"
        >
          <div className="flex items-center gap-2 rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-elevated)]/60 px-3 py-2 focus-within:border-[var(--accent)] transition-colors">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about attendance, hostel timings, mess rebate, library fines, scholarships..."
              className="flex-1 bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
              disabled={loading}
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-sm font-semibold text-white disabled:opacity-45 transition-opacity cursor-pointer"
              style={{ backgroundColor: "var(--accent)" }}
            >
              <Send className="w-4 h-4" />
              <span className="hidden sm:inline">Ask</span>
            </button>
          </div>
        </form>
      </section>

      {/* Right Drawer: Retrieval Inspector */}
      {showInspector && (
        <aside className="lg:col-span-4 xl:col-span-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex flex-col max-h-[700px] overflow-y-auto">
          <div className="flex items-center justify-between gap-2 pb-3 border-b border-[var(--border-subtle)]">
            <div className="flex items-center gap-2">
              <FileSearch className="w-4 h-4 text-[var(--accent-text)]" />
              <h3 className="text-sm font-bold">Retrieval Inspector</h3>
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-[var(--bg-elevated)] text-[var(--text-secondary)]">
              Top K = 3
            </span>
          </div>

          {!inspectedResponse ? (
            <div className="flex-1 flex flex-col items-center justify-center text-center p-6 text-xs text-[var(--text-muted)]">
              <Layers className="w-8 h-8 mb-2 opacity-50" />
              Ask a question or click &ldquo;Inspect&rdquo; on any assistant message to view live
              BM25 ranks, dense ranks, RRF scores, and cosine relevance checks.
            </div>
          ) : (
            <div className="mt-3 space-y-4 text-xs">
              <div className="rounded-xl bg-[var(--bg-elevated)] p-3 space-y-1.5">
                <div className="text-[var(--text-muted)] font-semibold uppercase tracking-wider text-[10px]">
                  Inspected Query
                </div>
                <p className="text-[var(--text-primary)] font-medium">{inspectedResponse.question}</p>
                <div className="flex flex-wrap gap-2 pt-1 font-mono text-[11px]">
                  <span className="px-2 py-0.5 rounded bg-[var(--bg-surface)]">
                    mode: {inspectedResponse.mode}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-[var(--bg-surface)]">
                    ret: {inspectedResponse.timing.retrieval_seconds.toFixed(4)}s
                  </span>
                  <span className="px-2 py-0.5 rounded bg-[var(--bg-surface)]">
                    gen: {inspectedResponse.timing.generation_seconds.toFixed(2)}s
                  </span>
                </div>
              </div>

              {/* Relevance Threshold Meter */}
              <div className="rounded-xl border border-[var(--border-subtle)] p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--text-secondary)]">
                    Max Cosine Similarity vs Threshold
                  </span>
                  <span className="font-mono font-bold">
                    {inspectedResponse.max_dense_score.toFixed(4)} /{" "}
                    {inspectedResponse.relevance_threshold.toFixed(2)}
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[var(--bg-elevated)] overflow-hidden relative">
                  <div
                    className={`h-full rounded-full transition-all ${
                      inspectedResponse.max_dense_score >= inspectedResponse.relevance_threshold
                        ? "bg-emerald-500"
                        : "bg-amber-500"
                    }`}
                    style={{
                      width: `${Math.min(100, Math.max(4, inspectedResponse.max_dense_score * 100))}%`,
                    }}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                  <span>
                    Refusal Status:{" "}
                    <strong className={inspectedResponse.refused ? "text-amber-500" : "text-emerald-500"}>
                      {inspectedResponse.refused ? "REFUSED" : "ACCEPTED"}
                    </strong>
                  </span>
                  <span>Model: {inspectedResponse.model}</span>
                </div>
              </div>

              {/* Ranked Chunks Breakdown */}
              <div className="space-y-2.5">
                <div className="text-[var(--text-muted)] font-semibold uppercase tracking-wider text-[10px]">
                  Top 3 Retrieved Chunks
                </div>
                {inspectedResponse.retrieved_chunks.map((chunk) => (
                  <div
                    key={chunk.id}
                    className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-3 space-y-2"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-bold text-[var(--accent-text)]">
                        Rank #{chunk.rank} · {chunk.id}
                      </span>
                      <button
                        type="button"
                        onClick={() => onOpenCitation(chunk.page, chunk.id)}
                        className="px-2 py-0.5 rounded-md bg-[var(--accent-soft)] text-[var(--accent-text)] font-semibold cursor-pointer"
                      >
                        Page {chunk.page}
                      </button>
                    </div>

                    <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
                      <div className="rounded-lg bg-[var(--bg-surface)] px-2 py-1">
                        <div className="text-[var(--text-muted)] text-[10px]">Dense Rank</div>
                        <div className="font-semibold">
                          {chunk.dense_rank ?? "-"} ({chunk.dense_score?.toFixed(3) ?? "-"})
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--bg-surface)] px-2 py-1">
                        <div className="text-[var(--text-muted)] text-[10px]">BM25 Rank</div>
                        <div className="font-semibold">
                          {chunk.bm25_rank ?? "-"} ({chunk.bm25_score?.toFixed(2) ?? "-"})
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--bg-surface)] px-2 py-1">
                        <div className="text-[var(--text-muted)] text-[10px]">RRF Score</div>
                        <div className="font-semibold">
                          {chunk.rrf_score !== null ? chunk.rrf_score.toFixed(5) : "N/A"}
                        </div>
                      </div>
                    </div>

                    <p className="text-[var(--text-secondary)] leading-relaxed line-clamp-4">
                      {chunk.text}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>
      )}
    </div>
  );
}

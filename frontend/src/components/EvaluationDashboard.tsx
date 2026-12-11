import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  RefreshCw,
  Search,
  ShieldAlert,
} from "lucide-react";
import { fetchEvaluation } from "../api";
import type { EvaluationResponse, EvaluationRow } from "../types";

export function EvaluationDashboard() {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filterMode, setFilterMode] = useState<"all" | "answerable" | "refusal" | "diff">("all");
  const [searchTerm, setSearchTerm] = useState("");
  const [expandedQid, setExpandedQid] = useState<string | null>(null);

  async function loadData() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchEvaluation();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation results.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadData();
  }, []);

  const naive = data?.summaries["Naive RAG"];
  const hybrid = data?.summaries["Required (Hybrid)"];

  // Group paired Naive & Hybrid rows by question_id for clear side-by-side inspection
  const pairedQuestions = useMemo(() => {
    if (!data) return [];
    const map = new Map<
      string,
      { question_id: string; naive?: EvaluationRow; hybrid?: EvaluationRow }
    >();
    for (const row of data.rows) {
      const entry = map.get(row.question_id) ?? { question_id: row.question_id };
      if (row.pipeline === "Naive RAG") entry.naive = row;
      else entry.hybrid = row;
      map.set(row.question_id, entry);
    }
    return Array.from(map.values()).filter((item) => {
      const refRow = item.hybrid ?? item.naive;
      if (!refRow) return false;
      if (filterMode === "answerable" && refRow.expected_refusal === "YES") return false;
      if (filterMode === "refusal" && refRow.expected_refusal === "NO") return false;
      if (filterMode === "diff") {
        const diffHit = item.naive?.hit_at_3 !== item.hybrid?.hit_at_3;
        const diffCorr = item.naive?.answer_correctness !== item.hybrid?.answer_correctness;
        const diffFaith = item.naive?.faithfulness !== item.hybrid?.faithfulness;
        const diffRef = item.naive?.actual_refusal !== item.hybrid?.actual_refusal;
        if (!diffHit && !diffCorr && !diffFaith && !diffRef) return false;
      }
      if (searchTerm.trim()) {
        const q = searchTerm.toLowerCase();
        return (
          refRow.question_id.toLowerCase().includes(q) ||
          refRow.question.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [data, filterMode, searchTerm]);

  const metricsChartData = useMemo(() => {
    if (!naive || !hybrid) return [];
    return [
      {
        metric: "Hit Rate @ 3",
        "Naive RAG": Number((naive.hit_rate_at_3 * 100).toFixed(1)),
        "Hybrid RAG": Number((hybrid.hit_rate_at_3 * 100).toFixed(1)),
      },
      {
        metric: "MRR",
        "Naive RAG": Number((naive.mrr * 100).toFixed(1)),
        "Hybrid RAG": Number((hybrid.mrr * 100).toFixed(1)),
      },
      {
        metric: "Correctness",
        "Naive RAG": Number((naive.answer_correctness * 100).toFixed(1)),
        "Hybrid RAG": Number((hybrid.answer_correctness * 100).toFixed(1)),
      },
      {
        metric: "Faithfulness",
        "Naive RAG": Number((naive.faithfulness * 100).toFixed(1)),
        "Hybrid RAG": Number((hybrid.faithfulness * 100).toFixed(1)),
      },
      {
        metric: "Refusal Rate",
        "Naive RAG": Number((naive.refusal_rate * 100).toFixed(1)),
        "Hybrid RAG": Number((hybrid.refusal_rate * 100).toFixed(1)),
      },
    ];
  }, [naive, hybrid]);

  const latencyChartData = useMemo(() => {
    if (!naive || !hybrid) return [];
    return [
      {
        pipeline: "Naive RAG",
        Retrieval: Number(naive.avg_retrieval_time_seconds.toFixed(4)),
        Generation: Number(naive.avg_generation_time_seconds.toFixed(3)),
      },
      {
        pipeline: "Required (Hybrid)",
        Retrieval: Number(hybrid.avg_retrieval_time_seconds.toFixed(4)),
        Generation: Number(hybrid.avg_generation_time_seconds.toFixed(3)),
      },
    ];
  }, [naive, hybrid]);

  if (loading) {
    return (
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-12 text-center text-sm text-[var(--text-secondary)]">
        Loading real evaluation metrics from results.csv...
      </div>
    );
  }

  if (error || !naive || !hybrid) {
    return (
      <div className="rounded-2xl border border-amber-500/40 bg-[var(--amber-soft)] p-6 text-sm text-[var(--amber-text)] space-y-2">
        <div className="flex items-center gap-2 font-bold">
          <AlertCircle className="w-5 h-5" />
          Evaluation Results Not Available Yet
        </div>
        <p>{error || "Run `python main.py` to generate results.csv."}</p>
        <button
          type="button"
          onClick={loadData}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[var(--bg-surface)] text-[var(--text-primary)] border border-[var(--border-subtle)] text-xs font-semibold cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retry
        </button>
      </div>
    );
  }

  const kpis = [
    {
      label: "Hit Rate @ 3",
      naive: `${(naive.hit_rate_at_3 * 100).toFixed(1)}%`,
      hybrid: `${(hybrid.hit_rate_at_3 * 100).toFixed(1)}%`,
      delta: hybrid.hit_rate_at_3 - naive.hit_rate_at_3,
    },
    {
      label: "Mean Reciprocal Rank",
      naive: naive.mrr.toFixed(4),
      hybrid: hybrid.mrr.toFixed(4),
      delta: hybrid.mrr - naive.mrr,
    },
    {
      label: "Answer Correctness",
      naive: `${(naive.answer_correctness * 100).toFixed(1)}%`,
      hybrid: `${(hybrid.answer_correctness * 100).toFixed(1)}%`,
      delta: hybrid.answer_correctness - naive.answer_correctness,
    },
    {
      label: "Faithfulness",
      naive: `${(naive.faithfulness * 100).toFixed(1)}%`,
      hybrid: `${(hybrid.faithfulness * 100).toFixed(1)}%`,
      delta: hybrid.faithfulness - naive.faithfulness,
    },
    {
      label: "Refusal Rate (Out-of-Scope)",
      naive: `${(naive.refusal_rate * 100).toFixed(1)}%`,
      hybrid: `${(hybrid.refusal_rate * 100).toFixed(1)}%`,
      delta: hybrid.refusal_rate - naive.refusal_rate,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        {kpis.map((kpi) => {
          const improved = kpi.delta > 0.0001;
          const tied = Math.abs(kpi.delta) <= 0.0001;
          return (
            <div
              key={kpi.label}
              className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 space-y-2.5"
            >
              <div className="text-xs font-semibold text-[var(--text-secondary)]">
                {kpi.label}
              </div>
              <div className="flex items-baseline justify-between">
                <div>
                  <div className="text-[11px] text-[var(--text-muted)]">Hybrid RAG</div>
                  <div className="text-xl font-extrabold font-mono text-[var(--accent-text)]">
                    {kpi.hybrid}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[11px] text-[var(--text-muted)]">Naive RAG</div>
                  <div className="text-sm font-bold font-mono text-[var(--text-secondary)]">
                    {kpi.naive}
                  </div>
                </div>
              </div>
              <div className="text-[11px] font-mono">
                <span
                  className={`px-2 py-0.5 rounded-full ${
                    improved
                      ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                      : tied
                        ? "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
                        : "bg-amber-500/15 text-amber-600 dark:text-amber-400"
                  }`}
                >
                  {improved
                    ? `+${(kpi.delta * 100).toFixed(1)} pts vs Naive`
                    : tied
                      ? "Tied with Naive"
                      : `${(kpi.delta * 100).toFixed(1)} pts vs Naive`}
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Wrongful Refusal & Latency Strips */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-[var(--accent-soft)] text-[var(--accent-text)] flex items-center justify-center">
              <ShieldAlert className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold">Wrongful In-Scope Refusals</div>
              <div className="text-xs text-[var(--text-secondary)]">
                Answerable questions ({hybrid.answerable_count} total) mistakenly refused
              </div>
            </div>
          </div>
          <div className="text-right font-mono text-xs space-y-1">
            <div>
              Hybrid: <strong>{hybrid.wrongful_refusals}</strong>
            </div>
            <div className="text-[var(--text-secondary)]">
              Naive: <strong>{naive.wrongful_refusals}</strong>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-[var(--bg-elevated)] text-[var(--indigo-accent)] flex items-center justify-center">
              <Clock className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold">Average Per-Question Latency</div>
              <div className="text-xs text-[var(--text-secondary)]">
                Retrieval vs LLM answer generation timing
              </div>
            </div>
          </div>
          <div className="text-right font-mono text-xs space-y-1">
            <div>
              Hybrid: <strong>{hybrid.avg_total_time_seconds.toFixed(2)}s</strong> (ret{" "}
              {hybrid.avg_retrieval_time_seconds.toFixed(3)}s)
            </div>
            <div className="text-[var(--text-secondary)]">
              Naive: <strong>{naive.avg_total_time_seconds.toFixed(2)}s</strong> (ret{" "}
              {naive.avg_retrieval_time_seconds.toFixed(3)}s)
            </div>
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-8 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
          <div className="flex items-center gap-2 mb-4">
            <BarChart3 className="w-4 h-4 text-[var(--accent-text)]" />
            <h3 className="text-sm font-bold">
              Pipeline Comparison Across Five Mandatory Metrics (%)
            </h3>
          </div>
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metricsChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="metric" tick={{ fontSize: 12, fill: "var(--text-secondary)" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: "var(--text-secondary)" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-strong)",
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Naive RAG" fill="#6366f1" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Hybrid RAG" fill="#14b8a6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
          <div className="flex items-center gap-2 mb-4">
            <Clock className="w-4 h-4 text-[var(--accent-text)]" />
            <h3 className="text-sm font-bold">Latency Breakdown (Seconds)</h3>
          </div>
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latencyChartData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="pipeline" tick={{ fontSize: 12, fill: "var(--text-secondary)" }} />
                <YAxis tick={{ fontSize: 12, fill: "var(--text-secondary)" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-strong)",
                    borderRadius: 12,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Retrieval" stackId="a" fill="#0ea5e9" />
                <Bar dataKey="Generation" stackId="a" fill="#14b8a6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Per-Question Evaluation Table */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-bold">
              Per-Question Evaluation ({pairedQuestions.length} of {data.total_questions} shown)
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">
              Direct reading from results.csv — click any question row to compare Naive vs Hybrid
              answers and retrieved chunk IDs.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5">
              <Search className="w-3.5 h-3.5 text-[var(--text-muted)]" />
              <input
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Filter questions..."
                className="bg-transparent text-xs focus:outline-none w-36 sm:w-48"
              />
            </div>

            {(["all", "answerable", "refusal", "diff"] as const).map((key) => (
              <button
                key={key}
                type="button"
                onClick={() => setFilterMode(key)}
                className={`px-3 py-1.5 rounded-xl text-xs font-semibold capitalize cursor-pointer ${
                  filterMode === key
                    ? "bg-[var(--accent)] text-white"
                    : "border border-[var(--border-subtle)] text-[var(--text-secondary)]"
                }`}
              >
                {key === "diff" ? "Differences" : key}
              </button>
            ))}
          </div>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-labelledby="eval-table-caption"
          className="eval-table-wrapper"
        >
          <table className="eval-table">
            <caption id="eval-table-caption" className="sr-only">
              Per-question comparative evaluation results for Naive RAG and Hybrid RAG
            </caption>
            <thead>
              <tr>
                <th>ID</th>
                <th>Question</th>
                <th>Type</th>
                <th>Hit@3 (N / H)</th>
                <th>RR (N / H)</th>
                <th>Correct (N / H)</th>
                <th>Faithful (N / H)</th>
                <th>Inspect</th>
              </tr>
            </thead>
            <tbody>
              {pairedQuestions.map(({ question_id, naive: n, hybrid: h }) => {
                const ref = h ?? n!;
                const isRefusal = ref.expected_refusal === "YES";
                const isOpen = expandedQid === question_id;
                return (
                  <tr key={question_id}>
                    <th>{question_id}</th>
                    <td data-label="Question" className="max-w-md">
                      {ref.question}
                    </td>
                    <td data-label="Type">
                      {isRefusal ? (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-[var(--amber-soft)] text-[var(--amber-text)]">
                          Out of Scope
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-[var(--accent-soft)] text-[var(--accent-text)]">
                          <CheckCircle2 className="w-3 h-3" />
                          Page {ref.reference_pages}
                        </span>
                      )}
                    </td>
                    <td data-label="Hit@3 (N / H)" className="font-mono whitespace-nowrap">
                      {isRefusal ? "N/A" : `${n?.hit_at_3 ?? "-"} / ${h?.hit_at_3 ?? "-"}`}
                    </td>
                    <td data-label="RR (N / H)" className="font-mono whitespace-nowrap">
                      {isRefusal
                        ? "N/A"
                        : `${n?.reciprocal_rank ?? "-"} / ${h?.reciprocal_rank ?? "-"}`}
                    </td>
                    <td data-label="Correct (N / H)" className="font-mono whitespace-nowrap">
                      {isRefusal
                        ? `Refused: ${n?.actual_refusal}/${h?.actual_refusal}`
                        : `${n?.answer_correctness ?? "-"} / ${h?.answer_correctness ?? "-"}`}
                    </td>
                    <td data-label="Faithful (N / H)" className="font-mono whitespace-nowrap">
                      {isRefusal
                        ? "N/A"
                        : `${n?.faithfulness || "N/A"} / ${h?.faithfulness || "N/A"}`}
                    </td>
                    <td data-label="Inspect">
                      <button
                        type="button"
                        onClick={() => setExpandedQid(isOpen ? null : question_id)}
                        className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--accent-text)] cursor-pointer"
                      >
                        {isOpen ? "Hide" : "Details"}
                        {isOpen ? (
                          <ChevronUp className="w-3.5 h-3.5" />
                        ) : (
                          <ChevronDown className="w-3.5 h-3.5" />
                        )}
                      </button>
                      {isOpen && (
                        <div className="mt-3 p-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] space-y-2 text-xs min-w-[260px]">
                          {ref.reference_answer && (
                            <div>
                              <strong className="text-[var(--text-primary)]">Reference:</strong>{" "}
                              <span className="text-[var(--text-secondary)]">
                                {ref.reference_answer}
                              </span>
                            </div>
                          )}
                          <div>
                            <strong className="text-[var(--indigo-accent)]">Naive RAG:</strong>{" "}
                            <span className="text-[var(--text-secondary)]">
                              [{n?.retrieved_chunk_ids}] — {n?.generated_answer}
                            </span>
                          </div>
                          <div>
                            <strong className="text-[var(--accent-text)]">Hybrid RAG:</strong>{" "}
                            <span className="text-[var(--text-secondary)]">
                              [{h?.retrieved_chunk_ids}] — {h?.generated_answer}
                            </span>
                          </div>
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

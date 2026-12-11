import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  GitBranch,
  GraduationCap,
  MessageSquare,
  Monitor,
  Moon,
  Sun,
} from "lucide-react";
import { fetchHealth, fetchStats } from "./api";
import { ChatView } from "./components/ChatView";
import { DocumentViewer } from "./components/DocumentViewer";
import { EvaluationDashboard } from "./components/EvaluationDashboard";
import { PipelineVisualizer } from "./components/PipelineVisualizer";
import type { AppTab, HealthResponse, StatsResponse, ThemePreference } from "./types";

const THEME_STORAGE_KEY = "color-scheme";

function getStoredTheme(): ThemePreference {
  try {
    const val = localStorage.getItem(THEME_STORAGE_KEY);
    if (val === "light" || val === "dark") return val;
  } catch {
    // ignore
  }
  return "system";
}

function applyThemeMeta(pref: ThemePreference) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", pref === "system" ? "light dark" : pref);
  }
  try {
    if (pref === "system") {
      localStorage.removeItem(THEME_STORAGE_KEY);
    } else {
      localStorage.setItem(THEME_STORAGE_KEY, pref);
    }
  } catch {
    // ignore
  }
}

export function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("chat");
  const [theme, setTheme] = useState<ThemePreference>(() => getStoredTheme());
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [docPage, setDocPage] = useState<number>(1);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | undefined>(undefined);

  useEffect(() => {
    applyThemeMeta(theme);
  }, [theme]);

  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === THEME_STORAGE_KEY) {
        setTheme(getStoredTheme());
      }
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchStats().then(setStats).catch(() => setStats(null));
  }, []);

  function handleOpenCitation(page: number, chunkId?: string) {
    setDocPage(page);
    setHighlightedChunkId(chunkId);
    setActiveTab("document");
  }

  function cycleTheme() {
    setTheme((prev) => (prev === "system" ? "dark" : prev === "dark" ? "light" : "system"));
  }

  const tabs: { id: AppTab; label: string; icon: typeof MessageSquare }[] = [
    { id: "chat", label: "Assistant", icon: MessageSquare },
    { id: "document", label: "Scanned Handbook", icon: BookOpen },
    { id: "pipeline", label: "Pipeline", icon: GitBranch },
    { id: "evaluation", label: "Evaluation", icon: BarChart3 },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Top Navigation Chrome */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <div
              className="w-10 h-10 rounded-2xl flex items-center justify-center text-white shadow-sm"
              style={{ backgroundColor: "var(--accent)" }}
            >
              <GraduationCap className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-extrabold tracking-tight">CampusGPT</h1>
                <span className="hidden sm:inline-block text-[11px] font-mono px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--accent-text)] font-semibold">
                  Image-to-Text RAG
                </span>
              </div>
              <p className="text-xs text-[var(--text-muted)]">
                Greenfield Institute of Technology · Your campus knowledge, one question away.
              </p>
            </div>
          </div>

          {/* Primary Tabs */}
          <nav
            role="tablist"
            aria-label="CampusGPT views"
            className="flex items-center gap-1 overflow-x-auto"
          >
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isSelected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs sm:text-sm font-semibold rounded-xl transition-colors whitespace-nowrap cursor-pointer ${
                    isSelected
                      ? "text-[var(--accent-text)] bg-[var(--accent-soft)]/50"
                      : "text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)]"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Status Pill & Theme Switcher */}
          <div className="flex items-center gap-2">
            <div
              className="hidden md:inline-flex items-center gap-2 px-3 py-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-xs"
              title="Backend & LLM status"
            >
              <Activity
                className={`w-3.5 h-3.5 ${
                  health?.status === "ok" ? "text-emerald-500" : "text-amber-500"
                }`}
              />
              <span className="font-medium">
                {health
                  ? `${health.vector_store_count} chunks · ${health.llm_model}`
                  : "Connecting backend..."}
              </span>
            </div>

            <button
              type="button"
              onClick={cycleTheme}
              aria-label={`Theme: ${theme}. Click to cycle theme.`}
              title={`Theme: ${theme}`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              {theme === "dark" ? (
                <Moon className="w-3.5 h-3.5" />
              ) : theme === "light" ? (
                <Sun className="w-3.5 h-3.5" />
              ) : (
                <Monitor className="w-3.5 h-3.5" />
              )}
              <span className="capitalize">{theme}</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {activeTab === "chat" && <ChatView onOpenCitation={handleOpenCitation} />}
        {activeTab === "document" && (
          <DocumentViewer
            stats={stats}
            selectedPage={docPage}
            highlightedChunkId={highlightedChunkId}
            onSelectPage={(p) => {
              setDocPage(p);
              setHighlightedChunkId(undefined);
            }}
          />
        )}
        {activeTab === "pipeline" && <PipelineVisualizer stats={stats} />}
        {activeTab === "evaluation" && <EvaluationDashboard />}
      </main>
    </div>
  );
}

export default App;

import type {
  ChatResponse,
  EvaluationResponse,
  HealthResponse,
  RetrievalMode,
  StatsResponse,
} from "./types";

const API_BASE = "";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) message = String(data.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  return handleJson<HealthResponse>(res);
}

export async function fetchStats(): Promise<StatsResponse> {
  const res = await fetch(`${API_BASE}/api/stats`);
  return handleJson<StatsResponse>(res);
}

export async function sendChatQuery(
  question: string,
  mode: RetrievalMode
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode }),
  });
  return handleJson<ChatResponse>(res);
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch(`${API_BASE}/api/evaluation`);
  return handleJson<EvaluationResponse>(res);
}

export async function fetchPageChunks(
  pageNum: number
): Promise<{ page: number; chunks: { id: string; text: string; page: number; char_length: number }[] }> {
  const res = await fetch(`${API_BASE}/api/document/page/${pageNum}/chunks`);
  return handleJson(res);
}

export function getScannedPageImageUrl(pageNum: number): string {
  return `${API_BASE}/api/document/page/${pageNum}/image`;
}

export function getScannedPdfDownloadUrl(): string {
  return `${API_BASE}/api/document`;
}

export type RetrievalMode = "hybrid" | "naive";
export type AppTab = "chat" | "document" | "pipeline" | "evaluation";
export type ThemePreference = "system" | "light" | "dark";

export interface HealthResponse {
  status: string;
  indexed_chunks: number;
  vector_store_count: number;
  llm_provider: string;
  llm_model: string;
  is_genuine_llm: boolean;
}

export interface PageTitleInfo {
  page: number;
  title: string;
  chars: number;
}

export interface StatsResponse {
  document: {
    filename: string;
    pages: number;
    dpi: number;
    text_layer_chars: number;
    total_ocr_chars: number;
    page_titles: PageTitleInfo[];
  };
  cleaning: {
    chars_before: number;
    chars_after: number;
    counts: Record<string, number>;
  };
  chunking: {
    method: string;
    similarity_threshold: number;
    min_chars: number;
    max_chars: number;
    cross_page: boolean;
    total_chunks: number;
    min_length: number;
    avg_length: number;
    max_length: number;
  };
  embedding: {
    model: string;
    dimension: number;
    vectors_created: number;
    time_seconds: number;
  };
  vector_store: {
    store: string;
    collection: string;
    distance_metric: string;
    vectors_stored: number;
  };
  retrieval: {
    top_k: number;
    rrf_k: number;
    relevance_threshold: number;
  };
  llm: {
    provider: string;
    model: string;
    is_genuine_llm: boolean;
  };
}

export interface RetrievedChunk {
  rank: number;
  id: string;
  page: number;
  source: string;
  text: string;
  dense_rank: number | null;
  dense_score: number | null;
  bm25_rank: number | null;
  bm25_score: number | null;
  rrf_score: number | null;
}

export interface ChatResponse {
  question: string;
  mode: RetrievalMode;
  answer: string;
  cited_pages: number[];
  refused: boolean;
  refusal_reason: string | null;
  max_dense_score: number;
  relevance_threshold: number;
  provider: string;
  model: string;
  is_genuine_llm: boolean;
  retrieved_chunks: RetrievedChunk[];
  timing: {
    retrieval_seconds: number;
    generation_seconds: number;
    total_seconds: number;
  };
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  meta?: ChatResponse;
  error?: string;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  messages: ChatMessage[];
}

export interface PipelineSummary {
  pipeline: string;
  answerable_count: number;
  unanswerable_count: number;
  hit_rate_at_3: number;
  mrr: number;
  answer_correctness: number;
  faithfulness: number;
  refusal_rate: number;
  wrongful_refusals: number;
  avg_retrieval_time_seconds: number;
  avg_generation_time_seconds: number;
  avg_total_time_seconds: number;
}

export interface EvaluationRow {
  pipeline: string;
  question_id: string;
  question: string;
  reference_answer: string;
  generated_answer: string;
  reference_pages: string;
  relevant_chunk_ids: string;
  retrieved_chunk_ids: string;
  retrieved_pages: string;
  hit_at_3: string;
  reciprocal_rank: string;
  answer_correctness: string;
  faithfulness: string;
  expected_refusal: string;
  actual_refusal: string;
  correct_refusal: string;
  retrieval_time_seconds: string;
  generation_time_seconds: string;
  total_time_seconds: string;
  evaluation_notes: string;
}

export interface EvaluationResponse {
  summaries: Record<string, PipelineSummary>;
  rows: EvaluationRow[];
  total_questions: number;
}

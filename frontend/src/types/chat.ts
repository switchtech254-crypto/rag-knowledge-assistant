
export interface Source {
  source_id: string;
  chunk_id: string | null;
  document_name: string | null;
  section: string | null;
  pages: number[] | string[];
  rank: number | null;
  retrieval_score: number | null;
  dense_score: number | null;
  bm25_score: number | null;
}

export interface Timings {
  retrieval?: number;
  context?: number;
  generation?: number;
  total?: number;
  [key: string]: number | undefined;
}

export interface ChatResponse {
  query: string;
  answer: string;
  answer_type: string;
  citation_integrity_passed: boolean;
  invalid_citations: string[];
  sources: Source[];
  retrieval_candidate_count: number;
  included_count: number;
  context_token_count: number;
  context_budget: number;
  skipped_chunk_ids: string[];
  timings: Timings;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  response?: ChatResponse;
  error?: string;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: string;
  updatedAt: string;
}

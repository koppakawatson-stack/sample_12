export interface DocumentItem {
  id: string;
  filename: string;
  file_hash: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  status: "processing" | "ready" | "failed";
  is_scanned: boolean;
  ocr_applied: boolean;
  summary?: string | null;
  upload_timestamp: string;
}

export interface UploadItemResult {
  filename: string;
  status: "ingested" | "duplicate" | "failed";
  document?: DocumentItem | null;
  message: string;
}

export interface MultiUploadResponse {
  uploaded_count: number;
  duplicate_count: number;
  failed_count: number;
  results: UploadItemResult[];
}

export interface Citation {
  document_id?: string | null;
  document_name: string;
  page_number: number;
  chunk_id: string;
  quoted_evidence: string;
}

export interface PerformanceMetrics {
  retrieval_latency_ms: number;
  rerank_latency_ms: number;
  generation_latency_ms: number;
  verification_latency_ms: number;
  total_latency_ms: number;
  retrieved_chunks_count: number;
  reranked_chunks_count: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface VerificationSummary {
  grounding_score: number;
  citations_verified: number;
  citations_rejected: number;
  hallucination_flagged: boolean;
  verification_notes?: string | null;
}

export interface ChatResponse {
  conversation_id: string;
  message_id: string;
  question: string;
  standalone_query: string;
  answer: string;
  confidence: number;
  citations: Citation[];
  insufficient_evidence: boolean;
  conflicts_detected: string[];
  metrics: PerformanceMetrics;
  verification: VerificationSummary;
}

export interface MessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  confidence?: number | null;
  insufficient_evidence: boolean;
  conflicts_detected?: string[];
  metrics?: PerformanceMetrics | null;
  verification?: VerificationSummary | null;
  feedback_rating?: "helpful" | "unhelpful" | null;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail {
  id: string;
  title: string;
  messages: MessageItem[];
  created_at: string;
  updated_at: string;
}

export interface ChunkPreview {
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_id: string;
  chunk_index: number;
  source: string;
  content: string;
  upload_timestamp: string;
  section_title?: string | null;
  token_count: number;
}

export interface DocumentPagePreview {
  document_id: string;
  document_name: string;
  page_number: number;
  total_pages: number;
  text: string;
  is_scanned_page: boolean;
  chunks_on_page: ChunkPreview[];
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  llm_provider: string;
  llm_configured: boolean;
  embedding_model: string;
  reranker_enabled: boolean;
  document_count: number;
  chunk_count: number;
}

export interface AnalyticsResponse {
  total_documents: number;
  total_chunks: number;
  total_conversations: number;
  total_queries: number;
  unanswered_queries: number;
  hallucination_blocks: number;
  helpful_feedback_count: number;
  unhelpful_feedback_count: number;
  avg_retrieval_latency_ms: number;
  avg_generation_latency_ms: number;
  avg_total_latency_ms: number;
  avg_tokens_per_query: number;
  top_queries: { question: string; count: number }[];
  knowledge_gaps: { question: string; created_at: string }[];
}

export interface SummarizeResponse {
  document_id: string;
  document_name: string;
  summary: string;
  page_count: number;
  cached: boolean;
}

export interface CompareResponse {
  topic: string;
  comparison: string;
  citations: Citation[];
  conflicts_detected: string[];
  insufficient_evidence: boolean;
}

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { apiClient } from "../api/client";

vi.mock("../api/client", () => ({
  apiClient: {
    getHealth: vi.fn(),
    listDocuments: vi.fn(),
    listConversations: vi.fn(),
    uploadDocuments: vi.fn(),
    deleteDocument: vi.fn(),
    getSourcePage: vi.fn(),
    getConversation: vi.fn(),
    deleteConversation: vi.fn(),
    sendChat: vi.fn(),
    streamChat: vi.fn(),
    submitFeedback: vi.fn(),
    getAnalytics: vi.fn(),
    summarizeDocument: vi.fn(),
    compareDocuments: vi.fn(),
  },
}));

const mockedClient = vi.mocked(apiClient);

describe("Enterprise Knowledge Assistant UI", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockedClient.getHealth.mockResolvedValue({
      status: "ok",
      app_name: "Enterprise Knowledge Assistant",
      version: "1.0.0",
      llm_provider: "gemini",
      llm_configured: true,
      embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
      reranker_enabled: true,
      document_count: 1,
      chunk_count: 4,
    });
    mockedClient.listDocuments.mockResolvedValue([
      {
        id: "doc-1",
        filename: "architecture_spec.pdf",
        file_hash: "abc123",
        file_size_bytes: 20480,
        page_count: 3,
        chunk_count: 4,
        status: "ready",
        is_scanned: false,
        ocr_applied: false,
        upload_timestamp: "2026-12-16T00:00:00Z",
      },
    ]);
    mockedClient.listConversations.mockResolvedValue([]);
    mockedClient.getSourcePage.mockResolvedValue({
      document_id: "doc-1",
      document_name: "architecture_spec.pdf",
      page_number: 2,
      total_pages: 3,
      text: "Section 2. Hybrid Retrieval uses ChromaDB and BM25 with Reciprocal Rank Fusion.",
      is_scanned_page: false,
      chunks_on_page: [
        {
          document_id: "doc-1",
          document_name: "architecture_spec.pdf",
          page_number: 2,
          chunk_id: "doc-1_p2_c0001",
          chunk_index: 1,
          source: "architecture_spec.pdf",
          content: "Hybrid Retrieval uses ChromaDB and BM25 with Reciprocal Rank Fusion.",
          upload_timestamp: "2026-12-16T00:00:00Z",
          token_count: 14,
        },
      ],
    });
  });

  it("renders workspace, documents, and opens upload modal", async () => {
    render(<App />);
    expect(await screen.findByText("architecture_spec.pdf")).toBeInTheDocument();
    expect(screen.getByText(/Ask Grounded Questions/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Upload PDFs/i }));
    expect(await screen.findByText("Upload Technical Documents")).toBeInTheDocument();
  });

  it("submits chat query, renders citations, and navigates to source preview", async () => {
    mockedClient.streamChat.mockImplementation(async (_payload, handlers) => {
      handlers.onStatus?.("Verified");
      handlers.onToken?.("Hybrid retrieval combines ChromaDB and BM25.");
      handlers.onFinal({
        conversation_id: "conv-1",
        message_id: "msg-1",
        question: "How does retrieval work?",
        standalone_query: "How does retrieval work?",
        answer: "Hybrid retrieval combines ChromaDB and BM25.",
        confidence: 0.94,
        citations: [
          {
            document_id: "doc-1",
            document_name: "architecture_spec.pdf",
            page_number: 2,
            chunk_id: "doc-1_p2_c0001",
            quoted_evidence: "Hybrid Retrieval uses ChromaDB and BM25",
          },
        ],
        insufficient_evidence: false,
        conflicts_detected: [],
        metrics: {
          retrieval_latency_ms: 14.5,
          rerank_latency_ms: 8.2,
          generation_latency_ms: 120.0,
          verification_latency_ms: 5.0,
          total_latency_ms: 147.7,
          retrieved_chunks_count: 6,
          reranked_chunks_count: 2,
          prompt_tokens: 150,
          completion_tokens: 30,
          total_tokens: 180,
        },
        verification: {
          grounding_score: 0.92,
          citations_verified: 1,
          citations_rejected: 0,
          hallucination_flagged: false,
        },
      });
    });

    render(<App />);
    const input = await screen.findByPlaceholderText(/Ask a technical question/i);
    fireEvent.change(input, { target: { value: "How does retrieval work?" } });
    fireEvent.click(screen.getByRole("button", { name: /Send message/i }));

    expect(await screen.findByText(/Hybrid retrieval combines ChromaDB and BM25\./i)).toBeInTheDocument();
    const citationBtn = await screen.findByText(/architecture_spec\.pdf · Page 2/i);
    fireEvent.click(citationBtn);

    await waitFor(() => {
      expect(mockedClient.getSourcePage).toHaveBeenCalledWith("doc-1", 2);
    });
    expect(await screen.findByText(/Page 2 of 3/i)).toBeInTheDocument();
  });
});

import type {
  AnalyticsResponse,
  ChatResponse,
  CompareResponse,
  ConversationDetail,
  ConversationSummary,
  DocumentItem,
  DocumentPagePreview,
  HealthResponse,
  MultiUploadResponse,
  SummarizeResponse,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const data = await response.json();
    return data?.message || data?.detail || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export const apiClient = {
  async getHealth(): Promise<HealthResponse> {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async listDocuments(): Promise<DocumentItem[]> {
    const res = await fetch(`${API_BASE}/documents`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    const data = await res.json();
    return data.documents || [];
  },

  uploadDocuments(
    files: File[],
    onProgress?: (percent: number) => void
  ): Promise<MultiUploadResponse> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      files.forEach((file) => formData.append("files", file));

      xhr.open("POST", `${API_BASE}/documents/upload`);
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(Math.round((event.loaded / event.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch {
            reject(new Error("Invalid JSON response from server."));
          }
        } else {
          try {
            const parsed = JSON.parse(xhr.responseText);
            reject(new Error(parsed?.message || `Upload failed (${xhr.status})`));
          } catch {
            reject(new Error(`Upload failed (${xhr.status})`));
          }
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload."));
      xhr.send(formData);
    });
  },

  async deleteDocument(documentId: string): Promise<void> {
    const res = await fetch(`${API_BASE}/documents/${documentId}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(await parseErrorMessage(res));
  },

  async getSourcePage(documentId: string, pageNumber: number): Promise<DocumentPagePreview> {
    const res = await fetch(`${API_BASE}/sources/${documentId}/pages/${pageNumber}`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async listConversations(): Promise<ConversationSummary[]> {
    const res = await fetch(`${API_BASE}/chat/history`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async getConversation(conversationId: string): Promise<ConversationDetail> {
    const res = await fetch(`${API_BASE}/chat/${conversationId}`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async deleteConversation(conversationId: string): Promise<void> {
    const res = await fetch(`${API_BASE}/chat/${conversationId}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(await parseErrorMessage(res));
  },

  async sendChat(payload: {
    question: string;
    conversation_id?: string | null;
    document_ids?: string[] | null;
  }): Promise<ChatResponse> {
    const res = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async streamChat(
    payload: {
      question: string;
      conversation_id?: string | null;
      document_ids?: string[] | null;
    },
    handlers: {
      onStatus?: (message: string) => void;
      onToken?: (text: string) => void;
      onFinal: (response: ChatResponse) => void;
    }
  ): Promise<void> {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok || !res.body) {
      throw new Error(await parseErrorMessage(res));
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "message";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        if (!line) {
          currentEvent = "message";
          continue;
        }
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const dataStr = line.slice(5).trim();
          if (!dataStr) continue;
          const parsed = JSON.parse(dataStr);
          if (currentEvent === "status" && handlers.onStatus) {
            handlers.onStatus(parsed.message || "");
          } else if (currentEvent === "token" && handlers.onToken) {
            handlers.onToken(parsed.text || "");
          } else if (currentEvent === "final") {
            handlers.onFinal(parsed as ChatResponse);
          }
        }
      }
    }
  },

  async submitFeedback(
    messageId: string,
    rating: "helpful" | "unhelpful",
    comment?: string
  ): Promise<void> {
    const res = await fetch(`${API_BASE}/chat/messages/${messageId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rating, comment }),
    });
    if (!res.ok) throw new Error(await parseErrorMessage(res));
  },

  async getAnalytics(): Promise<AnalyticsResponse> {
    const res = await fetch(`${API_BASE}/analytics`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async summarizeDocument(documentId: string, forceRefresh = false): Promise<SummarizeResponse> {
    const res = await fetch(
      `${API_BASE}/documents/${documentId}/summarize?force_refresh=${forceRefresh}`,
      { method: "POST" }
    );
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },

  async compareDocuments(topic: string, documentIds: string[]): Promise<CompareResponse> {
    const res = await fetch(`${API_BASE}/advanced/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, document_ids: documentIds }),
    });
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    return res.json();
  },
};

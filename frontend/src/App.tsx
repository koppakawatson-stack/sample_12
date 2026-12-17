import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  Menu,
  Send,
  ShieldCheck,
  Trash2,
  Upload,
} from "lucide-react";
import { apiClient } from "./api/client";
import { CompareModal, SummarizeModal } from "./components/AdvancedToolsModal";
import { DocumentPreviewPanel } from "./components/DocumentPreviewPanel";
import { DocumentUploadModal } from "./components/DocumentUploadModal";
import { MessageBubble } from "./components/MessageBubble";
import { PerformanceDashboard } from "./components/PerformanceDashboard";
import { Sidebar } from "./components/Sidebar";
import type {
  Citation,
  ConversationSummary,
  DocumentItem,
  HealthResponse,
  MessageItem,
} from "./types";

const SAMPLE_PROMPTS = [
  "Summarize the core architecture and retrieval pipeline across the uploaded documents.",
  "What security controls and prompt injection defenses are documented?",
  "Compare any differing thresholds or limits across the uploaded files.",
];

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageItem[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [question, setQuestion] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [streamStatus, setStreamStatus] = useState<string | null>(null);

  const [uploadOpen, setUploadOpen] = useState(false);
  const [analyticsOpen, setAnalyticsOpen] = useState(false);
  const [compareOpen, setCompareOpen] = useState(false);
  const [summarizeDoc, setSummarizeDoc] = useState<DocumentItem | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);

  const [toast, setToast] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const showToast = useCallback((type: "success" | "error", text: string) => {
    setToast({ type, text });
    window.setTimeout(() => setToast(null), 4000);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  const refreshWorkspace = useCallback(async () => {
    try {
      const [docs, convs, sysHealth] = await Promise.all([
        apiClient.listDocuments(),
        apiClient.listConversations(),
        apiClient.getHealth(),
      ]);
      setDocuments(docs);
      setConversations(convs);
      setHealth(sysHealth);
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Failed to connect to backend.");
    }
  }, [showToast]);

  useEffect(() => {
    refreshWorkspace();
  }, [refreshWorkspace]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamStatus]);

  const handleSelectConversation = async (convId: string) => {
    try {
      const detail = await apiClient.getConversation(convId);
      setActiveConversationId(detail.id);
      setMessages(detail.messages);
      setSidebarOpen(false);
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Could not load conversation.");
    }
  };

  const handleNewConversation = () => {
    setActiveConversationId(null);
    setMessages([]);
    setActiveCitation(null);
    setSidebarOpen(false);
  };

  const handleDeleteConversation = async (convId: string) => {
    try {
      await apiClient.deleteConversation(convId);
      if (convId === activeConversationId) {
        setActiveConversationId(null);
        setMessages([]);
      }
      await refreshWorkspace();
      showToast("success", "Conversation cleared.");
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Could not delete conversation.");
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    try {
      await apiClient.deleteDocument(docId);
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      await refreshWorkspace();
      showToast("success", "Document and associated vectors deleted.");
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Failed to delete document.");
    }
  };

  const handleToggleSelectDoc = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleFeedback = async (messageId: string, rating: "helpful" | "unhelpful") => {
    try {
      await apiClient.submitFeedback(messageId, rating);
      setMessages((prev) =>
        prev.map((m) => (m.id === messageId ? { ...m, feedback_rating: rating } : m))
      );
      showToast("success", "Feedback recorded.");
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Could not save feedback.");
    }
  };

  const submitQuestion = async (rawText: string) => {
    const trimmed = rawText.trim();
    if (!trimmed || isSending) return;

    const userMsg: MessageItem = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
      citations: [],
      insufficient_evidence: false,
      created_at: new Date().toISOString(),
    };
    const tempAssistantId = "streaming-temp";
    const placeholderAssistant: MessageItem = {
      id: tempAssistantId,
      role: "assistant",
      content: "",
      citations: [],
      insufficient_evidence: false,
      created_at: new Date().toISOString(),
    };

    setQuestion("");
    setIsSending(true);
    setStreamStatus("Searching knowledge base...");
    setMessages((prev) => [...prev, userMsg, placeholderAssistant]);

    try {
      await apiClient.streamChat(
        {
          question: trimmed,
          conversation_id: activeConversationId,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        },
        {
          onStatus: (statusMsg) => setStreamStatus(statusMsg),
          onToken: (tokenText) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, content: m.content + tokenText } : m
              )
            );
          },
          onFinal: (finalRes) => {
            setActiveConversationId(finalRes.conversation_id);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      id: finalRes.message_id,
                      role: "assistant",
                      content: finalRes.answer,
                      citations: finalRes.citations,
                      confidence: finalRes.confidence,
                      insufficient_evidence: finalRes.insufficient_evidence,
                      conflicts_detected: finalRes.conflicts_detected,
                      metrics: finalRes.metrics,
                      verification: finalRes.verification,
                      created_at: new Date().toISOString(),
                    }
                  : m
              )
            );
          },
        }
      );
      await refreshWorkspace();
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== tempAssistantId));
      showToast("error", err instanceof Error ? err.message : "Query failed.");
    } finally {
      setIsSending(false);
      setStreamStatus(null);
    }
  };

  return (
    <div className="flex h-screen overflow-hidden bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <Sidebar
        isOpen={sidebarOpen}
        onCloseMobile={() => setSidebarOpen(false)}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
        documents={documents}
        selectedDocIds={selectedDocIds}
        onToggleSelectDoc={handleToggleSelectDoc}
        onDeleteDocument={handleDeleteDocument}
        onSummarizeDocument={setSummarizeDoc}
        onOpenUpload={() => setUploadOpen(true)}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onSelectConversation={handleSelectConversation}
        onNewConversation={handleNewConversation}
        onDeleteConversation={handleDeleteConversation}
        onOpenAnalytics={() => setAnalyticsOpen(true)}
        onOpenCompare={() => setCompareOpen(true)}
        health={health}
      />

      {/* Main Workspace */}
      <main className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800 lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                {activeConversationId ? "Active Knowledge Session" : "Enterprise Knowledge Workspace"}
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Hybrid RAG · Cross-Encoder Reranking · Verified Page Citations
              </p>
            </div>
          </div>

          {activeConversationId && (
            <button
              onClick={() => handleDeleteConversation(activeConversationId)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear Chat
            </button>
          )}
        </header>

        {/* Toast Notification */}
        {toast && (
          <div className="fixed right-4 top-16 z-50 flex items-center gap-2 rounded-lg border px-3.5 py-2.5 text-xs shadow-lg bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700">
            {toast.type === "success" ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-500" />
            ) : (
              <AlertCircle className="h-4 w-4 text-rose-500" />
            )}
            <span>{toast.text}</span>
          </div>
        )}

        {/* Messages Area */}
        <div className="flex-1 overflow-y-auto px-4 py-6">
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.length === 0 ? (
              <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600 dark:bg-indigo-950/60 dark:text-indigo-400">
                  <ShieldCheck className="h-6 w-6" />
                </div>
                <h3 className="mt-4 text-lg font-semibold text-slate-900 dark:text-slate-100">
                  Ask Grounded Questions Across Technical Documents
                </h3>
                <p className="mx-auto mt-2 max-w-lg text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  Upload multiple PDFs to build a hybrid semantic + BM25 index. Every answer is
                  reranked, checked for hallucinations, defended against prompt injection, and
                  linked directly to verifiable source pages.
                </p>

                <div className="mt-5 flex justify-center">
                  <button
                    onClick={() => setUploadOpen(true)}
                    className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    Upload PDF Documents
                  </button>
                </div>

                {documents.length > 0 && (
                  <div className="mt-6 grid gap-2 text-left sm:grid-cols-3">
                    {SAMPLE_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        onClick={() => submitQuestion(prompt)}
                        className="rounded-xl border border-slate-200 p-3 text-xs text-slate-700 hover:border-indigo-400 hover:bg-indigo-50/50 dark:border-slate-800 dark:text-slate-300 dark:hover:border-indigo-600 dark:hover:bg-indigo-950/30"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              messages.map((msg) => (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  onSelectCitation={setActiveCitation}
                  onFeedback={handleFeedback}
                />
              ))
            )}

            {isSending && streamStatus && (
              <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400 pl-11">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600" />
                <span>{streamStatus}</span>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Input Composer */}
        <div className="border-t border-slate-200 bg-white px-4 py-3.5 dark:border-slate-800 dark:bg-slate-900">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submitQuestion(question);
            }}
            className="mx-auto flex max-w-3xl items-end gap-2"
          >
            <textarea
              rows={1}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitQuestion(question);
                }
              }}
              placeholder={
                documents.length === 0
                  ? "Upload at least one PDF document first, or ask a question..."
                  : "Ask a technical question across your uploaded documents..."
              }
              className="flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:focus:bg-slate-800"
            />
            <button
              type="submit"
              disabled={!question.trim() || isSending}
              className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
              aria-label="Send message"
            >
              {isSending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              <span className="hidden sm:inline">Ask</span>
            </button>
          </form>
        </div>
      </main>

      {/* Modals & Slide-over Citation Preview */}
      <DocumentUploadModal
        isOpen={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={refreshWorkspace}
      />

      <DocumentPreviewPanel
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
      />

      <PerformanceDashboard
        isOpen={analyticsOpen}
        onClose={() => setAnalyticsOpen(false)}
        health={health}
      />

      <SummarizeModal doc={summarizeDoc} onClose={() => setSummarizeDoc(null)} />

      <CompareModal
        isOpen={compareOpen}
        documents={documents}
        onClose={() => setCompareOpen(false)}
        onSelectCitation={(cit) => {
          setCompareOpen(false);
          setActiveCitation(cit);
        }}
      />
    </div>
  );
}

export default App;

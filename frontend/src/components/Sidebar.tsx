import {
  BarChart3,
  FileText,
  GitCompare,
  MessageSquare,
  Moon,
  Plus,
  ShieldCheck,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type { ConversationSummary, DocumentItem, HealthResponse } from "../types";

interface SidebarProps {
  isOpen: boolean;
  onCloseMobile: () => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  documents: DocumentItem[];
  selectedDocIds: string[];
  onToggleSelectDoc: (docId: string) => void;
  onDeleteDocument: (docId: string) => void;
  onSummarizeDocument: (doc: DocumentItem) => void;
  onOpenUpload: () => void;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  onSelectConversation: (convId: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (convId: string) => void;
  onOpenAnalytics: () => void;
  onOpenCompare: () => void;
  health: HealthResponse | null;
}

export function Sidebar({
  isOpen,
  onCloseMobile,
  theme,
  onToggleTheme,
  documents,
  selectedDocIds,
  onToggleSelectDoc,
  onDeleteDocument,
  onSummarizeDocument,
  onOpenUpload,
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onOpenAnalytics,
  onOpenCompare,
  health,
}: SidebarProps) {
  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-80 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 transition-transform duration-150 lg:static lg:translate-x-0 ${
          isOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-sm font-semibold text-slate-900 dark:text-slate-100 leading-tight">
                Enterprise Knowledge
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Autonomous RAG Assistant
              </p>
            </div>
          </div>
          <button
            onClick={onCloseMobile}
            className="rounded-md p-1 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Primary Actions */}
        <div className="grid grid-cols-2 gap-2 border-b border-slate-200 p-3 dark:border-slate-800">
          <button
            onClick={onNewConversation}
            className="flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-700"
          >
            <Plus className="h-3.5 w-3.5" />
            New Chat
          </button>
          <button
            onClick={onOpenUpload}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload PDFs
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-3 space-y-5">
          {/* Knowledge Base Documents */}
          <section>
            <div className="mb-2 flex items-center justify-between px-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Documents ({documents.length})
              </span>
              {documents.length >= 2 && (
                <button
                  onClick={onOpenCompare}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-700 dark:text-indigo-400"
                  title="Compare multiple documents"
                >
                  <GitCompare className="h-3 w-3" />
                  Compare
                </button>
              )}
            </div>

            {documents.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-200 p-3 text-center text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
                No documents uploaded yet. Upload technical PDFs to start.
              </div>
            ) : (
              <ul className="space-y-1.5">
                {documents.map((doc) => {
                  const isSelected = selectedDocIds.includes(doc.id);
                  return (
                    <li
                      key={doc.id}
                      className={`group rounded-lg border px-2.5 py-2 text-xs transition-colors ${
                        isSelected
                          ? "border-indigo-500 bg-indigo-50/70 dark:border-indigo-500/70 dark:bg-indigo-950/40"
                          : "border-slate-200 bg-slate-50/60 hover:bg-slate-100/70 dark:border-slate-800 dark:bg-slate-800/40 dark:hover:bg-slate-800"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <label className="flex min-w-0 flex-1 cursor-pointer items-start gap-2">
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => onToggleSelectDoc(doc.id)}
                            className="mt-0.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                            title="Filter chat queries to this document"
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5">
                              <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-600 dark:text-indigo-400" />
                              <span className="truncate font-medium text-slate-800 dark:text-slate-200">
                                {doc.filename}
                              </span>
                            </div>
                            <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                              {doc.page_count}p · {doc.chunk_count} chunks ·{" "}
                              <span className="text-emerald-600 dark:text-emerald-400">
                                {doc.status}
                              </span>
                            </p>
                          </div>
                        </label>
                        <div className="flex items-center gap-1">
                          <button
                            onClick={() => onSummarizeDocument(doc)}
                            className="rounded p-1 text-slate-400 hover:bg-white hover:text-indigo-600 dark:hover:bg-slate-700 dark:hover:text-indigo-300"
                            title="Summarize document"
                            aria-label={`Summarize ${doc.filename}`}
                          >
                            <Sparkles className="h-3.5 w-3.5" />
                          </button>
                          <button
                            onClick={() => onDeleteDocument(doc.id)}
                            className="rounded p-1 text-slate-400 hover:bg-white hover:text-rose-600 dark:hover:bg-slate-700 dark:hover:text-rose-400"
                            title="Delete document"
                            aria-label={`Delete ${doc.filename}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
            {selectedDocIds.length > 0 && (
              <p className="mt-1.5 px-1 text-[11px] text-indigo-600 dark:text-indigo-400">
                Scoped to {selectedDocIds.length} selected document(s)
              </p>
            )}
          </section>

          {/* Conversation History */}
          <section>
            <div className="mb-2 px-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Conversations ({conversations.length})
              </span>
            </div>

            {conversations.length === 0 ? (
              <p className="px-1 text-xs text-slate-400 dark:text-slate-500">
                No previous conversations.
              </p>
            ) : (
              <ul className="space-y-1">
                {conversations.map((conv) => {
                  const active = conv.id === activeConversationId;
                  return (
                    <li
                      key={conv.id}
                      className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs cursor-pointer ${
                        active
                          ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300 font-medium"
                          : "text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                      }`}
                      onClick={() => onSelectConversation(conv.id)}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-70" />
                        <span className="truncate">{conv.title}</span>
                      </div>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteConversation(conv.id);
                        }}
                        className="rounded p-1 opacity-0 group-hover:opacity-100 text-slate-400 hover:text-rose-600 dark:hover:text-rose-400"
                        aria-label={`Delete conversation ${conv.title}`}
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </div>

        {/* Footer Settings & Health */}
        <div className="border-t border-slate-200 p-3 dark:border-slate-800 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <button
              onClick={onOpenAnalytics}
              className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <BarChart3 className="h-3.5 w-3.5 text-indigo-500" />
              Analytics & Health
            </button>
            <button
              onClick={onToggleTheme}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              aria-label="Toggle color theme"
              title="Toggle light/dark theme"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
          {health && (
            <div className="flex items-center justify-between px-1 text-[11px] text-slate-500 dark:text-slate-400">
              <span className="flex items-center gap-1.5">
                <span
                  className={`h-2 w-2 rounded-full ${
                    health.llm_configured ? "bg-emerald-500" : "bg-amber-500"
                  }`}
                />
                {health.llm_provider.toUpperCase()}
                {!health.llm_configured && " (key missing)"}
              </span>
              <span>{health.chunk_count} vectors</span>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}

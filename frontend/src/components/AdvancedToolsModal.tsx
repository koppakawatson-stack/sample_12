import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { GitCompare, Loader2, Sparkles, X } from "lucide-react";
import { apiClient } from "../api/client";
import type { Citation, CompareResponse, DocumentItem, SummarizeResponse } from "../types";
import { CitationList } from "./CitationList";

interface SummarizeModalProps {
  doc: DocumentItem | null;
  onClose: () => void;
}

export function SummarizeModal({ doc, onClose }: SummarizeModalProps) {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<SummarizeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!doc) return null;

  const runSummarize = async (force = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.summarizeDocument(doc.id, force);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Summarization failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
      <div className="flex max-h-[82vh] w-full max-w-2xl flex-col rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-700 dark:bg-slate-900">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <div className="flex items-center gap-2 min-w-0">
            <Sparkles className="h-4 w-4 shrink-0 text-indigo-600" />
            <h2 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
              Document Summary: {doc.filename}
            </h2>
          </div>
          <button onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {!result && !loading && (
            <div className="text-center py-6 space-y-3">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Generate a grounded executive and technical summary across {doc.page_count} page(s).
              </p>
              <button
                onClick={() => runSummarize(false)}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700"
              >
                Generate Summary
              </button>
            </div>
          )}
          {loading && (
            <div className="flex items-center justify-center py-8 text-xs text-slate-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" />
              Synthesizing document summary...
            </div>
          )}
          {error && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/30 dark:text-rose-300">
              {error}
            </div>
          )}
          {result && (
            <div className="markdown-body text-sm text-slate-800 dark:text-slate-200">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{result.summary}</ReactMarkdown>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

interface CompareModalProps {
  isOpen: boolean;
  documents: DocumentItem[];
  onClose: () => void;
  onSelectCitation: (citation: Citation) => void;
}

export function CompareModal({
  isOpen,
  documents,
  onClose,
  onSelectCitation,
}: CompareModalProps) {
  const [topic, setTopic] = useState("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const toggleDoc = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleCompare = async (e: React.FormEvent) => {
    e.preventDefault();
    if (selectedIds.length < 2 || !topic.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await apiClient.compareDocuments(topic.trim(), selectedIds);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Comparison failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-700 dark:bg-slate-900">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <GitCompare className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Multi-Document Comparison & Conflict Detection
            </h2>
          </div>
          <button onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800">
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleCompare} className="p-5 space-y-4 overflow-y-auto">
          <div>
            <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              Select 2 or more documents to compare
            </label>
            <div className="grid gap-1.5 sm:grid-cols-2 max-h-32 overflow-y-auto">
              {documents.map((doc) => (
                <label
                  key={doc.id}
                  className="flex items-center gap-2 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs cursor-pointer dark:border-slate-700"
                >
                  <input
                    type="checkbox"
                    checked={selectedIds.includes(doc.id)}
                    onChange={() => toggleDoc(doc.id)}
                  />
                  <span className="truncate">{doc.filename}</span>
                </label>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              Comparison Topic or Question
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                placeholder="e.g., Security controls, SLA latency limits, or authentication design"
                className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              />
              <button
                type="submit"
                disabled={loading || selectedIds.length < 2 || !topic.trim()}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {loading ? "Comparing..." : "Compare"}
              </button>
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/30 dark:text-rose-300">
              {error}
            </div>
          )}

          {result && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950">
              <div className="markdown-body text-sm text-slate-800 dark:text-slate-200">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{result.comparison}</ReactMarkdown>
              </div>
              <CitationList citations={result.citations} onSelectCitation={onSelectCitation} />
            </div>
          )}
        </form>
      </div>
    </div>
  );
}

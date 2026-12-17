import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, FileText, Loader2, X } from "lucide-react";
import { apiClient } from "../api/client";
import type { Citation, DocumentPagePreview } from "../types";

interface DocumentPreviewPanelProps {
  citation: Citation | null;
  onClose: () => void;
}

function renderHighlightedText(text: string, quote: string) {
  const cleanQuote = quote.trim();
  if (!cleanQuote || cleanQuote.length < 8) {
    return <span>{text}</span>;
  }
  const lowerText = text.toLowerCase();
  const lowerQuote = cleanQuote.toLowerCase();
  const idx = lowerText.indexOf(lowerQuote);
  if (idx !== -1) {
    return (
      <>
        {text.slice(0, idx)}
        <mark className="rounded bg-amber-200 px-0.5 text-slate-900 dark:bg-amber-400/30 dark:text-amber-100">
          {text.slice(idx, idx + cleanQuote.length)}
        </mark>
        {text.slice(idx + cleanQuote.length)}
      </>
    );
  }
  // Fallback: highlight the first significant 5-word anchor phrase if exact match wraps lines
  const words = cleanQuote.split(/\s+/).filter((w) => w.length > 2);
  if (words.length >= 4) {
    const anchor = words.slice(0, 4).join(" ").toLowerCase();
    const anchorIdx = lowerText.indexOf(anchor);
    if (anchorIdx !== -1) {
      return (
        <>
          {text.slice(0, anchorIdx)}
          <mark className="rounded bg-amber-200 px-0.5 text-slate-900 dark:bg-amber-400/30 dark:text-amber-100">
            {text.slice(anchorIdx, anchorIdx + anchor.length)}
          </mark>
          {text.slice(anchorIdx + anchor.length)}
        </>
      );
    }
  }
  return <span>{text}</span>;
}

export function DocumentPreviewPanel({ citation, onClose }: DocumentPreviewPanelProps) {
  const [pageNumber, setPageNumber] = useState<number>(citation?.page_number || 1);
  const [preview, setPreview] = useState<DocumentPagePreview | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (citation) {
      setPageNumber(citation.page_number);
    }
  }, [citation]);

  useEffect(() => {
    if (!citation?.document_id) return;
    let active = true;
    setLoading(true);
    setError(null);
    apiClient
      .getSourcePage(citation.document_id, pageNumber)
      .then((data) => {
        if (active) setPreview(data);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load page preview.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [citation?.document_id, pageNumber]);

  if (!citation) return null;

  return (
    <aside className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5 dark:border-slate-800">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-slate-100">
            <FileText className="h-4 w-4 shrink-0 text-indigo-600 dark:text-indigo-400" />
            <span className="truncate">{citation.document_name}</span>
          </div>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Citation chunk: <code className="font-mono">{citation.chunk_id}</code>
          </p>
        </div>
        <button
          onClick={onClose}
          className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
          aria-label="Close source preview"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Cited Excerpt Callout */}
      <div className="border-b border-slate-200 bg-amber-50/70 px-4 py-3 dark:border-slate-800 dark:bg-amber-950/20">
        <p className="text-[11px] font-semibold uppercase tracking-wide text-amber-800 dark:text-amber-300">
          Cited Evidence (Page {citation.page_number})
        </p>
        <p className="mt-1 text-xs leading-relaxed text-slate-800 dark:text-slate-200">
          “{citation.quoted_evidence}”
        </p>
      </div>

      {/* Page Navigation Bar */}
      {preview && (
        <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2 text-xs dark:border-slate-800">
          <span className="font-medium text-slate-600 dark:text-slate-300">
            Page {preview.page_number} of {preview.total_pages}
          </span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setPageNumber((p) => Math.max(1, p - 1))}
              disabled={pageNumber <= 1 || loading}
              className="rounded border border-slate-200 p-1 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:hover:bg-slate-800"
              aria-label="Previous page"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => setPageNumber((p) => Math.min(preview.total_pages, p + 1))}
              disabled={pageNumber >= preview.total_pages || loading}
              className="rounded border border-slate-200 p-1 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:hover:bg-slate-800"
              aria-label="Next page"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Full Page Content */}
      <div className="flex-1 overflow-y-auto p-4">
        {loading ? (
          <div className="flex items-center justify-center py-12 text-xs text-slate-500">
            <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" />
            Loading page content...
          </div>
        ) : error ? (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/30 dark:text-rose-300">
            {error}
          </div>
        ) : preview ? (
          <div className="space-y-4">
            <div className="whitespace-pre-wrap rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs leading-relaxed text-slate-800 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-200">
              {pageNumber === citation.page_number
                ? renderHighlightedText(preview.text, citation.quoted_evidence)
                : preview.text}
            </div>

            {preview.chunks_on_page.length > 0 && (
              <div>
                <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                  Indexed Chunks on Page {preview.page_number}
                </h3>
                <div className="space-y-2">
                  {preview.chunks_on_page.map((chunk) => (
                    <div
                      key={chunk.chunk_id}
                      className={`rounded-lg border p-2.5 text-[11px] ${
                        chunk.chunk_id === citation.chunk_id
                          ? "border-indigo-400 bg-indigo-50/60 dark:border-indigo-500 dark:bg-indigo-950/30"
                          : "border-slate-200 dark:border-slate-800"
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[10px] text-slate-500">
                        <span>{chunk.chunk_id}</span>
                        <span>{chunk.token_count} tok</span>
                      </div>
                      <p className="mt-1 text-slate-700 dark:text-slate-300 line-clamp-4">
                        {chunk.content}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : null}
      </div>
    </aside>
  );
}

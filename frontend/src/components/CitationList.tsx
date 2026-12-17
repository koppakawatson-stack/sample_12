import { BookOpen, ExternalLink } from "lucide-react";
import type { Citation } from "../types";

interface CitationListProps {
  citations: Citation[];
  onSelectCitation: (citation: Citation) => void;
}

export function CitationList({ citations, onSelectCitation }: CitationListProps) {
  if (!citations || citations.length === 0) return null;

  return (
    <div className="mt-3 space-y-2 border-t border-slate-200 pt-3 dark:border-slate-700/70">
      <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
        <BookOpen className="h-3.5 w-3.5" />
        Verified Sources ({citations.length})
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
        {citations.map((citation, idx) => (
          <button
            key={`${citation.chunk_id}-${idx}`}
            type="button"
            onClick={() => onSelectCitation(citation)}
            className="group rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-left transition-colors hover:border-indigo-400 hover:bg-indigo-50/50 dark:border-slate-700 dark:bg-slate-800/60 dark:hover:border-indigo-500 dark:hover:bg-indigo-950/30"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="truncate text-xs font-semibold text-indigo-700 dark:text-indigo-300">
                {citation.document_name} · Page {citation.page_number}
              </span>
              <ExternalLink className="h-3 w-3 shrink-0 text-slate-400 group-hover:text-indigo-500" />
            </div>
            <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">
              “{citation.quoted_evidence}”
            </p>
          </button>
        ))}
      </div>
    </div>
  );
}

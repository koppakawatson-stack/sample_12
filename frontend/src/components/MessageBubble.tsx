import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  Bot,
  Clock,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
  User,
} from "lucide-react";
import type { Citation, MessageItem } from "../types";
import { CitationList } from "./CitationList";

interface MessageBubbleProps {
  message: MessageItem;
  onSelectCitation: (citation: Citation) => void;
  onFeedback: (messageId: string, rating: "helpful" | "unhelpful") => void;
}

export function MessageBubble({
  message,
  onSelectCitation,
  onFeedback,
}: MessageBubbleProps) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end gap-3">
        <div className="max-w-2xl rounded-2xl rounded-tr-sm bg-indigo-600 px-4 py-2.5 text-sm text-white shadow-sm">
          <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        </div>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-indigo-700 dark:bg-indigo-900/60 dark:text-indigo-300">
          <User className="h-4 w-4" />
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
        <Bot className="h-4 w-4" />
      </div>

      <div className="min-w-0 flex-1 max-w-3xl rounded-2xl rounded-tl-sm border border-slate-200 bg-white px-4 py-3.5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        {/* Verification Status Header */}
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {message.insufficient_evidence ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800 dark:bg-amber-950/60 dark:text-amber-300">
                <ShieldAlert className="h-3 w-3" />
                {message.verification?.hallucination_flagged
                  ? "Guardrail Refusal (Ungrounded)"
                  : "Insufficient Evidence"}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-medium text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300">
                <ShieldCheck className="h-3 w-3" />
                Grounded
                {message.verification
                  ? ` · ${(message.verification.grounding_score * 100).toFixed(0)}%`
                  : ""}
              </span>
            )}
            {typeof message.confidence === "number" && !message.insufficient_evidence && (
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Model confidence {(message.confidence * 100).toFixed(0)}%
              </span>
            )}
          </div>

          {/* Feedback Buttons */}
          {message.id !== "streaming-temp" && (
            <div className="flex items-center gap-1">
              <button
                onClick={() => onFeedback(message.id, "helpful")}
                className={`rounded p-1 text-xs transition-colors ${
                  message.feedback_rating === "helpful"
                    ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                    : "text-slate-400 hover:bg-slate-100 hover:text-slate-600 dark:hover:bg-slate-800"
                }`}
                aria-label="Mark answer helpful"
                title="Helpful"
              >
                <ThumbsUp className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => onFeedback(message.id, "unhelpful")}
                className={`rounded p-1 text-xs transition-colors ${
                  message.feedback_rating === "unhelpful"
                    ? "bg-rose-100 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
                    : "text-slate-400 hover:bg-slate-100 hover:text-slate-600 dark:hover:bg-slate-800"
                }`}
                aria-label="Mark answer unhelpful"
                title="Unhelpful"
              >
                <ThumbsDown className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>

        {/* Conflict Warning Banner */}
        {message.conflicts_detected && message.conflicts_detected.length > 0 && (
          <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/30 dark:text-amber-200">
            <div className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              Source Conflict Detected
            </div>
            <ul className="mt-1 list-disc pl-4 space-y-0.5">
              {message.conflicts_detected.map((conflict, idx) => (
                <li key={idx}>{conflict}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Markdown Answer Body */}
        <div className="markdown-body text-sm text-slate-800 dark:text-slate-200">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
        </div>

        {/* Clickable Citations */}
        <CitationList
          citations={message.citations}
          onSelectCitation={onSelectCitation}
        />

        {/* Latency & Chunk Telemetry Strip */}
        {message.metrics && (
          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-slate-100 pt-2 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3 w-3" />
              Total: {message.metrics.total_latency_ms.toFixed(0)}ms
            </span>
            <span>Retrieval: {message.metrics.retrieval_latency_ms.toFixed(0)}ms</span>
            <span>LLM: {message.metrics.generation_latency_ms.toFixed(0)}ms</span>
            <span>
              Chunks: {message.metrics.retrieved_chunks_count} →{" "}
              {message.metrics.reranked_chunks_count} reranked
            </span>
            {message.metrics.total_tokens > 0 && (
              <span>Tokens: {message.metrics.total_tokens}</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

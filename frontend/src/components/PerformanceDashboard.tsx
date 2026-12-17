import { useEffect, useState } from "react";
import { Activity, AlertTriangle, BarChart3, Clock, Database, Loader2, X } from "lucide-react";
import { apiClient } from "../api/client";
import type { AnalyticsResponse, HealthResponse } from "../types";

interface PerformanceDashboardProps {
  isOpen: boolean;
  onClose: () => void;
  health: HealthResponse | null;
}

export function PerformanceDashboard({
  isOpen,
  onClose,
  health,
}: PerformanceDashboardProps) {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setLoading(true);
    setError(null);
    apiClient
      .getAnalytics()
      .then(setAnalytics)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load analytics."))
      .finally(() => setLoading(false));
  }, [isOpen]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
      <div className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-700 dark:bg-slate-900">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-5 w-5 text-indigo-600 dark:text-indigo-400" />
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Performance & Monitoring Dashboard
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Retrieval latency, generation telemetry, knowledge gaps, and system health.
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
            aria-label="Close analytics modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {loading ? (
            <div className="flex items-center justify-center py-12 text-xs text-slate-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" />
              Loading operational metrics...
            </div>
          ) : error ? (
            <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700 dark:border-rose-900 dark:bg-rose-950/30 dark:text-rose-300">
              {error}
            </div>
          ) : analytics ? (
            <>
              {/* KPI Grid */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <StatCard
                  icon={<Database className="h-4 w-4 text-indigo-500" />}
                  label="Documents / Chunks"
                  value={`${analytics.total_documents} / ${analytics.total_chunks}`}
                />
                <StatCard
                  icon={<Activity className="h-4 w-4 text-emerald-500" />}
                  label="Total Queries"
                  value={`${analytics.total_queries}`}
                />
                <StatCard
                  icon={<Clock className="h-4 w-4 text-sky-500" />}
                  label="Avg Retrieval / Total"
                  value={`${analytics.avg_retrieval_latency_ms}ms / ${analytics.avg_total_latency_ms}ms`}
                />
                <StatCard
                  icon={<AlertTriangle className="h-4 w-4 text-amber-500" />}
                  label="Gaps / Hallucination Blocks"
                  value={`${analytics.unanswered_queries} / ${analytics.hallucination_blocks}`}
                />
              </div>

              {/* System Configuration Summary */}
              {health && (
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
                  <h3 className="font-semibold text-slate-800 dark:text-slate-200 mb-2">
                    System Health & Pipeline Configuration
                  </h3>
                  <div className="grid gap-2 sm:grid-cols-3 text-slate-600 dark:text-slate-300">
                    <div>Provider: <span className="font-mono font-medium">{health.llm_provider}</span></div>
                    <div>Embedder: <span className="font-mono">{health.embedding_model}</span></div>
                    <div>Reranker: <span className="font-medium">{health.reranker_enabled ? "Cross-Encoder Enabled" : "Disabled"}</span></div>
                    <div>Avg Generation: <span className="font-medium">{analytics.avg_generation_latency_ms} ms</span></div>
                    <div>Avg Tokens/Query: <span className="font-medium">{analytics.avg_tokens_per_query}</span></div>
                    <div>Feedback: <span className="font-medium">{analytics.helpful_feedback_count} 👍 / {analytics.unhelpful_feedback_count} 👎</span></div>
                  </div>
                </div>
              )}

              {/* Top Queries & Knowledge Gaps */}
              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-lg border border-slate-200 p-3.5 dark:border-slate-800">
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                    Frequent Queries
                  </h3>
                  {analytics.top_queries.length === 0 ? (
                    <p className="text-xs text-slate-400">No queries recorded yet.</p>
                  ) : (
                    <ul className="space-y-1.5 text-xs">
                      {analytics.top_queries.map((q, idx) => (
                        <li key={idx} className="flex items-center justify-between gap-2">
                          <span className="truncate text-slate-700 dark:text-slate-200">{q.question}</span>
                          <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] dark:bg-slate-800">
                            {q.count}×
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="rounded-lg border border-slate-200 p-3.5 dark:border-slate-800">
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                    Detected Knowledge Gaps
                  </h3>
                  {analytics.knowledge_gaps.length === 0 ? (
                    <p className="text-xs text-slate-400">No unanswered queries recorded.</p>
                  ) : (
                    <ul className="space-y-1.5 text-xs">
                      {analytics.knowledge_gaps.map((gap, idx) => (
                        <li key={idx} className="text-amber-800 dark:text-amber-300 truncate">
                          • {gap.question}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function StatCard({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-950">
      <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
        {icon}
        <span>{label}</span>
      </div>
      <p className="mt-1 text-sm font-semibold text-slate-900 dark:text-slate-100">{value}</p>
    </div>
  );
}

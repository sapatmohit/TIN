"use client";

import { useMemo } from "react";

interface Props {
  timings: Record<string, number>;
}

const LABELS: Record<string, string> = {
  parse: "JD Parse",
  embed: "Embedding",
  recall: "FAISS Recall",
  rerank: "Reranker",
  score: "Scoring",
};

export default function TimingBreakdown({ timings }: Props) {
  const entries = useMemo(() => {
    const total = Object.values(timings).reduce((a, b) => a + b, 0);
    return Object.entries(timings)
      .filter(([key]) => key !== "total_ms" && key !== "total")
      .map(([key, ms]) => ({
        key,
        label: LABELS[key] || key,
        ms,
        pct: total > 0 ? (ms / total) * 100 : 0,
      }));
  }, [timings]);

  const totalMs = useMemo(
    () => Object.values(timings).reduce((a, b) => a + b, 0),
    [timings]
  );

  if (entries.length === 0) return null;

  return (
    <div className="glass rounded-2xl p-5">
      <h2 className="mb-4 text-sm font-semibold text-[var(--color-text)]">
        Timing Breakdown
      </h2>

      <div className="space-y-2.5">
        {entries.map((entry, i) => (
          <div key={entry.key} style={{ animation: `slide-up 0.3s ease-out ${i * 0.05}s both` }}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="text-[var(--color-text-secondary)]">
                {entry.label}
              </span>
              <span className="font-mono text-[var(--color-text-muted)]">
                {entry.ms.toFixed(1)}ms{" "}
                <span className="text-[var(--color-text-muted)]">
                  ({entry.pct.toFixed(0)}%)
                </span>
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-[var(--color-border)]">
              <div
                className="h-full rounded-full transition-all duration-700 ease-out"
                style={{
                  width: `${Math.max(entry.pct, 1)}%`,
                  background:
                    entry.pct > 40
                      ? "var(--color-primary)"
                      : entry.pct > 15
                      ? "var(--color-accent)"
                      : "var(--color-text-muted)",
                }}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="mt-4 flex items-center justify-between border-t border-[var(--color-border)] pt-3 text-sm">
        <span className="font-semibold text-[var(--color-text)]">Total</span>
        <span className="font-mono font-semibold text-[var(--color-primary)]">
          {totalMs.toFixed(0)}ms
        </span>
      </div>
    </div>
  );
}

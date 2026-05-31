"use client";

import type { RankedCandidate } from "@/lib/types";

interface Props {
  results: RankedCandidate[];
  totalCandidates: number;
}

function ScoreBadge({ value }: { value: number }) {
  const color =
    value >= 0.8
      ? "bg-[var(--color-success)]/10 text-[var(--color-success)]"
      : value >= 0.5
      ? "bg-[var(--color-warning)]/10 text-[var(--color-warning)]"
      : "bg-[var(--color-danger)]/10 text-[var(--color-danger)]";

  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 font-mono text-xs font-semibold ${color}`}
    >
      {value.toFixed(3)}
    </span>
  );
}

export default function ResultsTable({ results, totalCandidates }: Props) {
  if (results.length === 0) return null;

  return (
    <div className="glass rounded-2xl overflow-hidden">
      <div className="border-b border-[var(--color-border)] px-5 py-4">
        <h2 className="text-sm font-semibold text-[var(--color-text)]">
          Ranked Shortlist
        </h2>
        <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
          Top {results.length} of {totalCandidates} candidates
        </p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-[var(--color-border)] text-xs text-[var(--color-text-muted)]">
              <th className="px-5 py-3 font-medium">Rank</th>
              <th className="px-5 py-3 font-medium">Name</th>
              <th className="px-5 py-3 font-medium">Final Score</th>
              <th className="px-5 py-3 font-medium">Semantic</th>
              <th className="px-5 py-3 font-medium">Skills</th>
              <th className="px-5 py-3 font-medium">Career</th>
              <th className="px-5 py-3 font-medium">Top Skills</th>
            </tr>
          </thead>
          <tbody>
            {results.map((r, i) => (
              <tr
                key={r.candidate_id}
                className="border-b border-[var(--color-border)]/50 transition-colors last:border-0 hover:bg-[var(--color-surface-hover)]/50"
                style={{
                  animation: `slide-up 0.3s ease-out ${i * 0.05}s both`,
                }}
              >
                <td className="px-5 py-3">
                  <span
                    className={`flex h-7 w-7 items-center justify-center rounded-full text-xs font-bold ${
                      r.rank === 1
                        ? "bg-yellow-500/20 text-yellow-400"
                        : r.rank === 2
                        ? "bg-gray-400/20 text-gray-300"
                        : r.rank === 3
                        ? "bg-amber-600/20 text-amber-500"
                        : "bg-[var(--color-surface-hover)] text-[var(--color-text-muted)]"
                    }`}
                  >
                    {r.rank}
                  </span>
                </td>
                <td className="px-5 py-3">
                  <span className="font-medium text-[var(--color-text)]">
                    {r.name || r.candidate_id}
                  </span>
                </td>
                <td className="px-5 py-3">
                  <ScoreBadge value={r.final_score} />
                </td>
                <td className="px-5 py-3 font-mono text-xs text-[var(--color-text-secondary)]">
                  {r.semantic_match.toFixed(3)}
                </td>
                <td className="px-5 py-3 font-mono text-xs text-[var(--color-text-secondary)]">
                  {r.skills_overlap.toFixed(3)}
                </td>
                <td className="px-5 py-3 font-mono text-xs text-[var(--color-text-secondary)]">
                  {r.career_signal.toFixed(3)}
                </td>
                <td className="max-w-[200px] truncate px-5 py-3 font-mono text-xs text-[var(--color-text-muted)]">
                  {r.top_matching_skills || "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

"use client";

export default function EmptyState() {
  return (
    <div className="glass rounded-2xl py-16 text-center">
      <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-[var(--color-primary)]/10">
        <svg
          className="h-7 w-7 text-[var(--color-primary)]"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
          strokeWidth={1.5}
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d="M3.75 3v11.25A2.25 2.25 0 006 16.5h2.25M3.75 3h-1.5m1.5 0h16.5m0 0h1.5m-1.5 0v11.25A2.25 2.25 0 0118 16.5h-2.25m-7.5 0h7.5m-7.5 0l-1 3m8.5-3l1 3m0 0l.5 1.5m-.5-1.5h-9.5m0 0l-.5 1.5m.75-9l3-3 2.148 2.148A12.061 12.061 0 0116.5 7.605"
          />
        </svg>
      </div>
      <h3 className="text-lg font-semibold text-[var(--color-text)]">
        Ready to rank some candidates
      </h3>
      <p className="mt-2 max-w-sm mx-auto text-sm text-[var(--color-text-muted)]">
        Paste a job description and candidate data above, then run the pipeline
        to see ranked results.
      </p>
      <div className="mt-6 flex justify-center gap-6 text-xs text-[var(--color-text-muted)]">
        <div className="flex items-center gap-1.5">
          <span className="flex h-1.5 w-1.5 rounded-full bg-[var(--color-primary)]" />
          Load Sample JD
        </div>
        <div className="flex items-center gap-1.5">
          <span className="flex h-1.5 w-1.5 rounded-full bg-[var(--color-accent)]" />
          Load Sample Candidates
        </div>
        <div className="flex items-center gap-1.5">
          <span className="flex h-1.5 w-1.5 rounded-full bg-[var(--color-success)]" />
          Hit Run Pipeline
        </div>
      </div>
    </div>
  );
}

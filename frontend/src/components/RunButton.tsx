"use client";

import { AppStatus, PipelineStage } from "@/lib/types";

interface Props {
  status: AppStatus;
  currentStage: PipelineStage | null;
  onRun: () => void;
  disabled: boolean;
}

const STAGE_LABELS: Record<PipelineStage, string> = {
  parse: "Parsing JD",
  embed: "Embedding candidates",
  recall: "FAISS recall",
  rerank: "Reranking",
  score: "Final scoring",
};

const STAGE_ORDER: PipelineStage[] = [
  "parse",
  "embed",
  "recall",
  "rerank",
  "score",
];

export default function RunButton({ status, currentStage, onRun, disabled }: Props) {
  const isLoading = status === "loading";
  const isDone = status === "done";
  const isError = status === "error";

  const activeIdx = currentStage ? STAGE_ORDER.indexOf(currentStage) : -1;

  return (
    <div className="glass rounded-2xl p-5">
      {/* Stage progress steps */}
      {isLoading && (
        <div className="mb-4 flex items-center justify-between px-1">
          {STAGE_ORDER.map((stage, i) => {
            const isActive = stage === currentStage;
            const isComplete = activeIdx > i;
            return (
              <div key={stage} className="flex flex-col items-center gap-1.5">
                <div
                  className={`flex h-7 w-7 items-center justify-center rounded-full text-[10px] font-bold transition-all duration-500 ${
                    isComplete
                      ? "bg-[var(--color-success)] text-white"
                      : isActive
                      ? "bg-[var(--color-primary)] text-white ring-2 ring-[var(--color-primary)]/40"
                      : "border border-[var(--color-border)] text-[var(--color-text-muted)]"
                  }`}
                >
                  {isComplete ? (
                    <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={3}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                    </svg>
                  ) : (
                    i + 1
                  )}
                </div>
                <span
                  className={`whitespace-nowrap text-[10px] ${
                    isActive
                      ? "font-medium text-[var(--color-primary)]"
                      : isComplete
                      ? "text-[var(--color-success)]"
                      : "text-[var(--color-text-muted)]"
                  }`}
                >
                  {STAGE_LABELS[stage]}
                </span>
              </div>
            );
          })}
        </div>
      )}

      {/* Button */}
      <button
        onClick={onRun}
        disabled={disabled || isLoading}
        className={`group relative w-full overflow-hidden rounded-xl px-6 py-3.5 text-sm font-semibold transition-all duration-300 ${
          isDone
            ? "bg-[var(--color-success)] text-white"
            : isError
            ? "bg-[var(--color-danger)] text-white"
            : isLoading
            ? "cursor-wait bg-[var(--color-primary)] text-white"
            : "bg-[var(--color-primary)] text-white hover:bg-[var(--color-primary-hover)] active:scale-[0.98]"
        } disabled:cursor-not-allowed disabled:opacity-50`}
      >
        <span className="flex items-center justify-center gap-2">
          {isLoading ? (
            <>
              <svg className="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
              </svg>
              {currentStage
                ? STAGE_LABELS[currentStage]
                : "Running pipeline..."}
            </>
          ) : isDone ? (
            <>
              <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
              </svg>
              Complete
            </>
          ) : isError ? (
            <>
              <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
              Error
            </>
          ) : (
            <>
              <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              Run Pipeline
            </>
          )}
        </span>
      </button>
    </div>
  );
}

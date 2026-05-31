"use client";

import { useCallback, useRef, useState } from "react";
import type {
  AppState,
  CandidateProfile,
  PipelineStage,
} from "@/lib/types";
import { rankCandidates } from "@/lib/api";
import Header from "@/components/Header";
import JDForm from "@/components/JDForm";
import CandidatesUpload from "@/components/CandidatesUpload";
import PipelineParams from "@/components/PipelineParams";
import RunButton from "@/components/RunButton";
import ResultsTable from "@/components/ResultsTable";
import TimingBreakdown from "@/components/TimingBreakdown";
import EmptyState from "@/components/EmptyState";

const STAGE_LIST: PipelineStage[] = [
  "parse",
  "embed",
  "recall",
  "rerank",
  "score",
];

export default function Home() {
  const [state, setState] = useState<AppState>({
    jdText: "",
    candidatesJson: "",
    parsedCandidates: null,
    topK: 5,
    recallK: 50,
    status: "idle",
    currentStage: null,
    progressPct: 0,
    results: [],
    timings: {},
    totalCandidates: 0,
    errorMessage: null,
  });

  const progressRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const stageRef = useRef(0);

  const clearProgress = useCallback(() => {
    if (progressRef.current) {
      clearInterval(progressRef.current);
      progressRef.current = null;
    }
  }, []);

  const simulateProgress = useCallback(() => {
    stageRef.current = 0;
    progressRef.current = setInterval(() => {
      stageRef.current += 1;
      const idx = Math.min(stageRef.current - 1, STAGE_LIST.length - 1);
      const pct = Math.round(((stageRef.current) / STAGE_LIST.length) * 100);
      setState((s) => ({
        ...s,
        currentStage: STAGE_LIST[Math.min(idx, STAGE_LIST.length - 1)],
        progressPct: Math.min(pct, 95),
      }));
      if (stageRef.current > STAGE_LIST.length) {
        clearProgress();
      }
    }, 800);
  }, [clearProgress]);

  const handleRun = useCallback(async () => {
    clearProgress();

    let candidates: CandidateProfile[];
    try {
      candidates = JSON.parse(state.candidatesJson);
      if (!Array.isArray(candidates) || candidates.length === 0) {
        setState((s) => ({
          ...s,
          status: "error",
          errorMessage: "Candidates must be a non-empty JSON array.",
        }));
        return;
      }
    } catch {
      setState((s) => ({
        ...s,
        status: "error",
        errorMessage: "Invalid candidates JSON. Check the format.",
      }));
      return;
    }

    setState((s) => ({
      ...s,
      status: "loading",
      currentStage: "parse",
      progressPct: 0,
      results: [],
      timings: {},
      errorMessage: null,
    }));

    simulateProgress();

    try {
      const resp = await rankCandidates({
        jd_text: state.jdText,
        candidates,
        top_k: state.topK,
        stage1_recall_k: state.recallK,
      });

      clearProgress();

      setState((s) => ({
        ...s,
        status: "done",
        currentStage: null,
        progressPct: 100,
        results: resp.results,
        timings: resp.timing_ms,
        totalCandidates: resp.total_candidates,
      }));
    } catch (err: unknown) {
      clearProgress();
      const msg = err instanceof Error ? err.message : "Pipeline request failed";
      setState((s) => ({
        ...s,
        status: "error",
        currentStage: null,
        errorMessage: msg,
      }));
    }
  }, [state.jdText, state.candidatesJson, state.topK, state.recallK, clearProgress, simulateProgress]);

  const resetStatus = useCallback(() => {
    if (state.status !== "loading") {
      setState((s) => ({ ...s, status: "idle" }));
    }
  }, [state.status]);

  const canRun =
    state.jdText.trim().length > 0 &&
    state.parsedCandidates !== null &&
    state.parsedCandidates.length > 0 &&
    state.status !== "loading";

  return (
    <div className="min-h-screen">
      <Header />

      <main className="mx-auto max-w-7xl px-6 py-8">
        {/* Error banner */}
        {state.errorMessage && (
          <div className="glass mb-6 flex items-start gap-3 rounded-2xl border border-[var(--color-danger)]/30 p-4">
            <svg className="mt-0.5 h-5 w-5 shrink-0 text-[var(--color-danger)]" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4.5c-.77-.833-2.694-.833-3.464 0L3.34 16.5c-.77.833.192 2.5 1.732 2.5z" />
            </svg>
            <div className="flex-1">
              <p className="text-sm font-medium text-[var(--color-danger)]">Error</p>
              <p className="mt-0.5 text-xs text-[var(--color-text-secondary)]">
                {state.errorMessage}
              </p>
            </div>
            <button
              onClick={() => setState((s) => ({ ...s, errorMessage: null, status: "idle" }))}
              className="text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            >
              <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
        )}

        {/* Input grid */}
        <div className="mb-6 grid gap-6 lg:grid-cols-3">
          <JDForm
            value={state.jdText}
            onChange={(v) => {
              setState((s) => ({ ...s, jdText: v }));
              resetStatus();
            }}
          />
          <CandidatesUpload
            value={state.candidatesJson}
            onChange={(v) =>
              setState((s) => ({ ...s, candidatesJson: v }))
            }
            onParsed={(c) => {
              setState((s) => ({ ...s, parsedCandidates: c }));
              resetStatus();
            }}
          />
          <PipelineParams
            topK={state.topK}
            recallK={state.recallK}
            onTopKChange={(v) => setState((s) => ({ ...s, topK: v }))}
            onRecallKChange={(v) => setState((s) => ({ ...s, recallK: v }))}
          />
        </div>

        {/* Run button */}
        <div className="mb-6">
          <RunButton
            status={state.status}
            currentStage={state.currentStage}
            onRun={handleRun}
            disabled={!canRun}
          />
        </div>

        {/* Results */}
        {state.status === "done" && state.results.length > 0 ? (
          <div className="space-y-6">
            <ResultsTable
              results={state.results}
              totalCandidates={state.totalCandidates}
            />
            {Object.keys(state.timings).length > 0 && (
              <TimingBreakdown timings={state.timings} />
            )}
          </div>
        ) : state.status === "idle" || state.status === "error" ? (
          <EmptyState />
        ) : null}
      </main>
    </div>
  );
}

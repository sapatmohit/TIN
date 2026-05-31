import { RankRequest, RankResponse } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const STAGE_LABELS: Record<string, string> = {
  parse: "Parsing job description...",
  embed: "Embedding candidate profiles...",
  recall: "FAISS vector search...",
  rerank: "Cross-encoder reranking...",
  score: "Multi-signal scoring...",
};

export type ProgressCallback = (stage: string, pct: number) => void;

export async function rankCandidates(
  req: RankRequest,
  onProgress?: ProgressCallback
): Promise<RankResponse> {
  const stages = ["parse", "embed", "recall", "rerank", "score"];

  if (onProgress) {
    stages.forEach((stage, i) => {
      const pct = Math.round(((i + 1) / stages.length) * 100);
      setTimeout(() => onProgress(stage, pct), i * 1200);
    });
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);

  try {
    const resp = await fetch(`${API_BASE}/rank`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
      signal: controller.signal,
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || `Server error (${resp.status})`);
    }

    return resp.json();
  } finally {
    clearTimeout(timeout);
  }
}

export { STAGE_LABELS };

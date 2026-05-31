export interface CandidateProfile {
  id: string;
  name?: string;
  title?: string;
  skills?: string[];
  experience?: string;
  education?: string;
  location?: string;
  remote?: boolean;
}

export interface RankRequest {
  jd_text: string;
  candidates: CandidateProfile[];
  top_k?: number;
  stage1_recall_k?: number;
  weights?: Record<string, number>;
  field_map?: Record<string, string>;
}

export interface RankedCandidate {
  rank: number;
  candidate_id: string;
  name: string;
  final_score: number;
  semantic_match: number;
  skills_overlap: number;
  career_signal: number;
  metadata_match: number;
  behavioral_signal: number;
  top_matching_skills: string;
  explanation: string;
}

export interface RankResponse {
  status: string;
  total_candidates: number;
  returned_count: number;
  results: RankedCandidate[];
  timing_ms: Record<string, number>;
}

export type PipelineStage = "parse" | "embed" | "recall" | "rerank" | "score";
export type AppStatus = "idle" | "loading" | "done" | "error";

export interface AppState {
  jdText: string;
  candidatesJson: string;
  parsedCandidates: CandidateProfile[] | null;
  topK: number;
  recallK: number;
  status: AppStatus;
  currentStage: PipelineStage | null;
  progressPct: number;
  results: RankedCandidate[];
  timings: Record<string, number>;
  totalCandidates: number;
  errorMessage: string | null;
}

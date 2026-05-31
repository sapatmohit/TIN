"""FastAPI serving layer for TIN pipeline."""

import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

from config import FINAL_TOP_K, STAGE1_RECALL_K
from pipeline.embedder import CandidateEmbedder
from pipeline.indexer import FAISSIndexer
from pipeline.jd_parser import JDParser
from pipeline.reranker import CrossEncoderReranker
from pipeline.scorer import MultiSignalScorer


# ── Request / Response schemas ─────────────────────────────────────

class CandidateProfile(BaseModel):
    id: str
    name: str = ""
    title: str = ""
    skills: List[str] = Field(default_factory=list)
    experience: str = ""
    education: str = ""
    location: str = ""
    remote: bool = False


class RankRequest(BaseModel):
    jd_text: str
    candidates: List[CandidateProfile]
    top_k: int = FINAL_TOP_K
    stage1_recall_k: int = STAGE1_RECALL_K
    weights: Optional[Dict[str, float]] = None
    field_map: Optional[Dict[str, str]] = None


class RankedCandidate(BaseModel):
    rank: int
    candidate_id: str
    name: str
    final_score: float
    semantic_match: float
    skills_overlap: float
    career_signal: float
    metadata_match: float
    behavioral_signal: float
    top_matching_skills: str
    explanation: str


class RankResponse(BaseModel):
    status: str = "ok"
    total_candidates: int
    returned_count: int
    results: List[RankedCandidate]
    timing_ms: Dict[str, float]


class HealthResponse(BaseModel):
    status: str
    reranker_available: bool
    device: str
    version: str = "1.0.0"


# ── Lazy-loaded pipeline globals ───────────────────────────────────

_parser: Optional[JDParser] = None
_embedder: Optional[CandidateEmbedder] = None
_reranker: Optional[CrossEncoderReranker] = None


def _get_parser() -> JDParser:
    global _parser
    if _parser is None:
        _parser = JDParser()
    return _parser


def _get_embedder() -> CandidateEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = CandidateEmbedder()
    return _embedder


def _get_reranker(embedder) -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker(fallback_embedder=embedder)
    return _reranker


# ── App ────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("TIN API starting up — models will load on first request")
    yield
    logger.info("TIN API shutting down")


app = FastAPI(
    title="TIN — Talent Intelligence Network",
    description="Two-stage AI candidate ranking engine (BGE + FAISS + cross-encoder + multi-signal scoring)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — confirms API and model status."""
    reranker_avail = False
    try:
        from config import DEVICE
        embedder = _get_embedder()
        rr = CrossEncoderReranker(fallback_embedder=embedder)
        reranker_avail = rr.is_available()
    except Exception:
        pass

    return HealthResponse(
        status="ok",
        reranker_available=reranker_avail,
        device="mps",
    )


@app.post("/rank", response_model=RankResponse)
async def rank(req: RankRequest):
    """Run the full TIN pipeline and return ranked candidates."""
    timings: Dict[str, float] = {}
    t_start = time.perf_counter()

    # ── Validate ──────────────────────────────────────────────
    if not req.jd_text.strip():
        raise HTTPException(400, "jd_text must not be empty")
    if not req.candidates:
        raise HTTPException(400, "candidates list must not be empty")
    if req.top_k < 1:
        raise HTTPException(400, "top_k must be >= 1")

    candidates_dicts = [c.model_dump() for c in req.candidates]

    # ── Stage 1: Parse ────────────────────────────────────────
    t0 = time.perf_counter()
    parser = _get_parser()
    job_req = parser.parse(req.jd_text)
    timings["parse_ms"] = (time.perf_counter() - t0) * 1000
    logger.info(f"Parsed JD: {len(job_req.required_skills)} skills, seniority={job_req.seniority}")

    # ── Stage 2: Embed ────────────────────────────────────────
    t0 = time.perf_counter()
    embedder = _get_embedder()
    if req.field_map:
        embedder.field_map = req.field_map
    embeddings = embedder.embed_candidates(candidates_dicts)
    timings["embed_ms"] = (time.perf_counter() - t0) * 1000

    # ── Stage 3: FAISS recall ────────────────────────────────
    t0 = time.perf_counter()
    indexer = FAISSIndexer(dimension=embeddings.shape[1])
    candidate_ids = [c["id"] for c in candidates_dicts]
    indexer.fit(embeddings, candidate_ids)
    jd_embedding = embedder.embed_text(req.jd_text)
    recalled_ids, _ = indexer.search(jd_embedding, req.stage1_recall_k)
    timings["recall_ms"] = (time.perf_counter() - t0) * 1000

    id_to_candidate = {c["id"]: c for c in candidates_dicts}
    recalled = [id_to_candidate[cid] for cid in recalled_ids if cid in id_to_candidate]

    # ── Stage 4: Rerank ──────────────────────────────────────
    t0 = time.perf_counter()
    reranker = _get_reranker(embedder)
    reranked = reranker.rerank(req.jd_text, recalled, top_k=req.top_k)
    timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

    # ── Stage 5: Score ───────────────────────────────────────
    t0 = time.perf_counter()
    scorer = MultiSignalScorer(job_req, weights=req.weights)
    scored = scorer.score(reranked)
    timings["score_ms"] = (time.perf_counter() - t0) * 1000

    top_results = scored[: req.top_k]

    timings["total_ms"] = (time.perf_counter() - t_start) * 1000

    logger.info(
        f"Ranked {len(top_results)}/{len(candidates_dicts)} candidates "
        f"in {timings['total_ms']:.0f}ms"
    )

    return RankResponse(
        status="ok",
        total_candidates=len(candidates_dicts),
        returned_count=len(top_results),
        results=[RankedCandidate(**r) for r in top_results],
        timing_ms=timings,
    )


# ── CLI entry ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)

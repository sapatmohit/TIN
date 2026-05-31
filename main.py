import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from rich.console import Console
from rich.table import Table

from config import STAGE1_RECALL_K, FINAL_TOP_K, OUTPUT_COLUMNS, OUTPUT_DIR
from pipeline.jd_parser import parse_jd
from pipeline.embedder import CandidateEmbedder
from pipeline.indexer import FAISSIndexer
from pipeline.reranker import CrossEncoderReranker
from pipeline.scorer import MultiSignalScorer

load_dotenv()
console = Console()


def load_json(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def load_text(path: Path) -> str:
    with open(path) as f:
        return f.read()


def run_pipeline(jd_path: Path, candidates_path: Path, top_k: int = FINAL_TOP_K):
    logger.info("=== TIN Pipeline ===")

    # Stage 0: Load & Parse
    logger.info("[0] Loading data...")
    jd_text = load_text(jd_path)
    candidates = load_json(candidates_path)
    logger.info(f"     JD loaded | {len(candidates)} candidates")

    job_req = parse_jd(jd_text)
    logger.info(
        f"     Parsed JD: {len(job_req.required_skills)} required skills, "
        f"seniority={job_req.seniority}, domain={job_req.domain}"
    )

    # Stage 1: Embedding
    logger.info("[1] Embedding candidates (BGE large)...")
    t0 = time.perf_counter()
    embedder = CandidateEmbedder()
    embeddings = embedder.embed_candidates(candidates)
    t1 = time.perf_counter()
    logger.info(f"     {embeddings.shape[0]} vectors × {embeddings.shape[1]} dim in {t1-t0:.2f}s")

    # Stage 2: FAISS recall
    logger.info("[2] FAISS IVF recall (top {})...".format(STAGE1_RECALL_K))
    t0 = time.perf_counter()
    indexer = FAISSIndexer(dimension=embeddings.shape[1])
    candidate_ids = [c["id"] for c in candidates]
    indexer.fit(embeddings, candidate_ids)

    jd_embedding = embedder.embed([jd_text])[0]
    recalled_ids, recall_scores = indexer.search(jd_embedding, STAGE1_RECALL_K)
    t1 = time.perf_counter()
    logger.info(f"     Recalled {len(recalled_ids)} candidates in {t1-t0:.3f}s")

    id_to_candidate = {c["id"]: c for c in candidates}
    recalled_candidates = [id_to_candidate[cid] for cid in recalled_ids]

    # Stage 3: Rerank
    logger.info("[3] Cross-encoder reranking (top {} → top {})...".format(STAGE1_RECALL_K, top_k))
    t0 = time.perf_counter()
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(jd_text, recalled_candidates, top_k=STAGE1_RECALL_K)
    t1 = time.perf_counter()
    logger.info(f"     Reranked {len(reranked)} candidates in {t1-t0:.2f}s")

    # Stage 4: Multi-signal scoring
    logger.info("[4] Multi-signal scoring...")
    scorer = MultiSignalScorer(job_req)
    scored = scorer.score(reranked)

    # Output
    logger.info(f"     {len(scored)} candidates passed MIN_SCORE_CUTOFF")
    logger.info("[5] Writing results...")

    table = Table(title="TIN Ranked Shortlist")
    for col in OUTPUT_COLUMNS:
        table.add_column(col, no_wrap=col == "candidate_id")

    for r in scored[:top_k]:
        row = [str(r.get(c, "")) for c in OUTPUT_COLUMNS]
        table.add_row(*row)

    console.print(table)

    import csv
    out_path = OUTPUT_DIR / "ranked_candidates.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(scored[:top_k])

    logger.info(f"     CSV written → {out_path}")
    logger.info("=== Done ===")


def main():
    parser = argparse.ArgumentParser(description="TIN — Talent Intelligence Network")
    parser.add_argument("--jd", type=str, default="data/sample/job_description.txt", help="Path to JD text file")
    parser.add_argument("--candidates", type=str, default="data/sample/candidates.json", help="Path to candidates JSON")
    parser.add_argument("--top_k", type=int, default=FINAL_TOP_K, help="Number of top candidates to output")
    args = parser.parse_args()

    jd_path = Path(args.jd)
    candidates_path = Path(args.candidates)

    if not jd_path.exists():
        logger.error(f"JD file not found: {jd_path}")
        sys.exit(1)
    if not candidates_path.exists():
        logger.error(f"Candidates file not found: {candidates_path}")
        sys.exit(1)

    run_pipeline(jd_path, candidates_path, top_k=args.top_k)


if __name__ == "__main__":
    main()

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from rich.console import Console
from rich.table import Table

from config import STAGE1_RECALL_K, FINAL_TOP_K, MIN_SCORE_CUTOFF, OUTPUT_COLUMNS, OUTPUT_DIR, DATA_DIR, CACHE_DIR
from pipeline.jd_parser import JDParser
from pipeline.embedder import CandidateEmbedder
from pipeline.indexer import FAISSIndexer
from pipeline.reranker import CrossEncoderReranker
from pipeline.scorer import MultiSignalScorer

load_dotenv()
console = Console()

logger.remove()
logger.add(sys.stderr, format="<g>{time:HH:mm:ss}</g> | <lvl>{level: <7}</lvl> | {message}", level="INFO")
logger.add(OUTPUT_DIR / "pipeline.log", level="DEBUG", rotation="10 MB")


def load_json(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def load_text(path: Path) -> str:
    with open(path) as f:
        return f.read()


def print_stage(stage: int, total: int, label: str):
    console.print(f"\n[bold cyan]Stage {stage}/{total}[/bold cyan] — [bold]{label}[/bold]")


def run_pipeline(jd_path: Path, candidates_path: Path, top_k: int = FINAL_TOP_K, json_output: bool = False):
    total_stages = 5
    timings = {}

    logger.info("=" * 50)
    logger.info("TIN — Talent Intelligence Network")
    logger.info("=" * 50)

    # Stage 0: Load & Parse
    print_stage(1, total_stages, "JD Parsing")
    t0 = time.perf_counter()
    jd_text = load_text(jd_path)
    candidates = load_json(candidates_path)
    logger.info(f"JD loaded ({len(jd_text)} chars) | {len(candidates)} candidates loaded")

    parser = JDParser()
    job_req = parser.parse(jd_text)
    t1 = time.perf_counter()
    timings["parse"] = t1 - t0
    logger.info(
        f"Parsed JD: {len(job_req.required_skills)} required skills, "
        f"{len(job_req.preferred_skills)} preferred, "
        f"seniority={job_req.seniority}, "
        f"experience={job_req.experience_range}, "
        f"domain={job_req.domain}"
    )
    console.print(f"  [green]✓[/green] Skills: {', '.join(job_req.required_skills[:8])}{'...' if len(job_req.required_skills) > 8 else ''}")
    console.print(f"  [green]✓[/green] Seniority: {job_req.seniority or 'detected'}")
    console.print(f"  [green]✓[/green] Experience: {job_req.experience_range}")

    # Stage 1: Embedding
    print_stage(2, total_stages, "Candidate Embedding (BGE large)")
    t0 = time.perf_counter()
    embedder = CandidateEmbedder(cache_dir=CACHE_DIR)
    embeddings = embedder.embed_candidates(candidates)
    t1 = time.perf_counter()
    timings["embed"] = t1 - t0
    console.print(f"  [green]✓[/green] {embeddings.shape[0]} vectors × {embeddings.shape[1]} dim in {t1-t0:.2f}s")

    # Stage 2: FAISS recall
    print_stage(3, total_stages, f"FAISS IVF Recall (top {STAGE1_RECALL_K})")
    t0 = time.perf_counter()
    indexer = FAISSIndexer(dimension=embeddings.shape[1])

    for i, c in enumerate(candidates):
        if "id" not in c:
            c["id"] = f"CAND-{i+1:04d}"
    candidate_ids = [c["id"] for c in candidates]
    indexer.fit(embeddings, candidate_ids)

    jd_embedding = embedder.embed_text(jd_text)
    recalled_ids, recall_scores = indexer.search(jd_embedding, STAGE1_RECALL_K)
    t1 = time.perf_counter()
    timings["recall"] = t1 - t0
    logger.info(f"Recalled {len(recalled_ids)} candidates in {t1-t0:.3f}s")
    console.print(f"  [green]✓[/green] Recalled {len(recalled_ids)} candidates in {(t1-t0)*1000:.1f}ms")

    id_to_candidate = {c["id"]: c for c in candidates}
    recalled_candidates = [id_to_candidate[cid] for cid in recalled_ids if cid in id_to_candidate]

    # Stage 3: Reranking
    print_stage(4, total_stages, f"Cross-Encoder Reranking (top {STAGE1_RECALL_K} → top {top_k})")
    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(fallback_embedder=embedder)
    reranked = reranker.rerank(jd_text, recalled_candidates, top_k=top_k)
    t1 = time.perf_counter()
    timings["rerank"] = t1 - t0
    logger.info(f"Reranked {len(reranked)} candidates in {t1-t0:.2f}s")
    console.print(f"  [green]✓[/green] Reranked {len(reranked)} candidates in {t1-t0:.2f}s")

    # Stage 4: Scoring
    print_stage(5, total_stages, "Multi-Signal Scoring")
    t0 = time.perf_counter()
    scorer = MultiSignalScorer(job_req)
    scored = scorer.score(reranked)
    t1 = time.perf_counter()
    timings["score"] = t1 - t0
    logger.info(f"Scored {len(scored)} candidates (passed MIN_SCORE_CUTOFF={MIN_SCORE_CUTOFF})")
    console.print(f"  [green]✓[/green] {len(scored)} candidates passed MIN_SCORE_CUTOFF in {t1-t0:.2f}s")

    # Output results
    logger.info("[Output] Writing results...")
    top_results = scored[:top_k]

    if not top_results:
        logger.warning("No candidates passed the minimum score cutoff!")
        console.print("\n[yellow]⚠ No candidates met the minimum score threshold. Try lowering MIN_SCORE_CUTOFF or adjusting weights.[/yellow]")
        return

    table = Table(title=f"TIN Ranked Shortlist — Top {len(top_results)}", title_style="bold cyan")
    display_cols = ["rank", "candidate_id", "name", "final_score", "semantic_match", "skills_overlap", "top_matching_skills", "explanation"]
    for col in display_cols:
        style = "cyan" if col == "rank" else "green" if col == "name" else "white"
        table.add_column(col.replace("_", " ").title(), style=style, no_wrap=(col in ("candidate_id", "rank")))

    for r in top_results:
        row = [
            str(r.get("rank", "")),
            r.get("candidate_id", ""),
            r.get("name", ""),
            f"{r.get('final_score', 0):.4f}",
            f"{r.get('semantic_match', 0):.3f}",
            f"{r.get('skills_overlap', 0):.3f}",
            r.get("top_matching_skills", "")[:40],
            r.get("explanation", "")[:80],
        ]
        table.add_row(*row)

    console.print(table)

    # CSV output
    out_path = OUTPUT_DIR / "ranked_candidates.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(top_results)
    logger.info(f"CSV written → {out_path}")

    # JSON output
    if json_output:
        json_path = OUTPUT_DIR / "ranked_candidates.json"
        with open(json_path, "w") as f:
            json.dump(top_results, f, indent=2)
        logger.info(f"JSON written → {json_path}")

    # Timing summary
    total_time = sum(timings.values())
    console.print("\n[bold]Timing Summary[/bold]")
    for stage, secs in timings.items():
        pct = secs / total_time * 100
        console.print(f"  {stage:10s}: {secs:.3f}s ({pct:.0f}%)")
    console.print(f"  [bold]{'Total':10s}: {total_time:.3f}s[/bold]")
    console.print(f"\n[bold green]✓ Pipeline complete — {len(top_results)} candidates ranked[/bold green]")


def main():
    parser = argparse.ArgumentParser(
        description="TIN — Talent Intelligence Network",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --jd data/sample/job_description.txt --candidates data/sample/candidates.json
  python main.py --jd jd.txt --candidates pool.json --top_k 10 --json
        """,
    )
    parser.add_argument("--jd", type=str, default="data/sample/job_description.txt", help="Path to JD text file")
    parser.add_argument("--candidates", type=str, default="data/sample/candidates.json", help="Path to candidates JSON file")
    parser.add_argument("--top_k", type=int, default=FINAL_TOP_K, help=f"Number of top candidates (default: {FINAL_TOP_K})")
    parser.add_argument("--json", action="store_true", help="Also output results as JSON")
    parser.add_argument("--generate-sample", action="store_true", help="Generate sample data and exit")

    args = parser.parse_args()

    if args.generate_sample:
        from data.sample.generate_sample import generate_candidates
        sample_dir = DATA_DIR / "sample"
        sample_dir.mkdir(parents=True, exist_ok=True)

        candidates = generate_candidates(200)
        with open(sample_dir / "candidates.json", "w") as f:
            json.dump(candidates, f, indent=2)

        jd_text = """Senior Software Engineer (Backend)

We are looking for a Senior Software Engineer to join our backend team.

Required Skills:
- Python, Node.js, TypeScript
- PostgreSQL, MongoDB, Redis
- Docker, Kubernetes, AWS
- REST APIs, GraphQL
- CI/CD pipelines

Preferred Skills:
- Machine learning experience
- Go programming language
- Kafka or similar message queues

Requirements:
- 5+ years of software engineering experience
- Senior level or above
- Remote-friendly
- Domain: SaaS enterprise

The ideal candidate is a strong backend engineer with experience building
distributed systems at scale.
"""
        with open(sample_dir / "job_description.txt", "w") as f:
            f.write(jd_text.strip())

        print(f"Generated {len(candidates)} candidates → {sample_dir / 'candidates.json'}")
        print(f"Generated job description → {sample_dir / 'job_description.txt'}")
        return

    jd_path = Path(args.jd)
    candidates_path = Path(args.candidates)

    if not jd_path.exists():
        logger.error(f"JD file not found: {jd_path}")
        logger.info("Run with --generate-sample to create sample data first")
        sys.exit(1)
    if not candidates_path.exists():
        logger.error(f"Candidates file not found: {candidates_path}")
        logger.info("Run with --generate-sample to create sample data first")
        sys.exit(1)

    run_pipeline(jd_path, candidates_path, top_k=args.top_k, json_output=args.json)


if __name__ == "__main__":
    main()

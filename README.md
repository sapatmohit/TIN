# TIN — Talent Intelligence Network

**Two-stage AI ranking engine for intelligent hiring**

## How It Works

### Stage 1: BGE large embeddings + FAISS IVF → recall top 200 in ~50ms
### Stage 2: BGE cross-encoder reranker → precision rank top 200 → top 20 in ~2-3s
### Stage 3: Multi-signal scoring layer → final weighted score + explanation

## Architecture

```
JD Text + Candidates
      ↓
JD Parser (skills, seniority, experience, domain)
      ↓
BGE Embedder (BAAI/bge-large-en-v1.5)
      ↓
FAISS IVF Index → top 200 recall (~50ms)
      ↓
BGE Cross-Encoder Reranker (BAAI/bge-reranker-large)
      ↓
Multi-Signal Scorer (semantic + skills + career + metadata + behavioral)
      ↓
Ranked Output CSV (top 20 with explanations)
```

## Scoring Formula

```
final_score = 0.40 × semantic_match
            + 0.25 × skills_overlap
            + 0.20 × career_signal
            + 0.10 × metadata_match
            + 0.05 × behavioral_signal
```

## Performance

| Metric | Value |
|--------|-------|
| 10,000 candidates | under 4 seconds end to end |
| Stage 1 recall (FAISS) | ~50ms |
| Stage 2 rerank (200 → 20) | ~2-3s |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
python main.py --jd data/sample/job_description.txt \
               --candidates data/sample/candidates.json \
               --top_k 20
```

## Output Format

| Column | Description |
|--------|-------------|
| rank | Final ranking position |
| candidate_id | Unique candidate identifier |
| name | Candidate name |
| final_score | Weighted composite score (0-1) |
| semantic_match | Cross-encoder similarity score |
| skills_overlap | Fraction of required skills matched |
| career_signal | Seniority alignment score |
| metadata_match | Domain + remote preference alignment |
| behavioral_signal | Leadership / behavioral indicators |
| top_matching_skills | Up to 5 highest-value matched skills |
| explanation | Human-readable breakdown of scoring |

## Tech Stack

| Component | Technology |
|-----------|------------|
| Embeddings | BAAI/bge-large-en-v1.5 (1024-dim) |
| Vector Search | FAISS IVF (Inner Product) |
| Reranking | BAAI/bge-reranker-large |
| Scoring | Weighted multi-signal fusion |
| Framework | Python, FastAPI (serving) |
| Acceleration | Apple MPS / CUDA |

## Adapting to Real Dataset

*This section will be updated once the pipeline is tested on real hiring data.*

## v2 Roadmap — TIN Social Footprint Layer

The next evolution of TIN adds a **social footprint scoring layer** that cross-verifies candidates against their public professional presence:

- **LinkedIn profile** — cross-verify experience, endorsements, recommendations
- **GitHub activity** — commit frequency, repo quality, language diversity
- **Twitter/X** — professional signal detection, thought leadership
- **Social Score** — introduced as a 6th weighted signal in the scoring formula

This layer transforms TIN from a resume-based ranker into a **holistic talent intelligence platform**.

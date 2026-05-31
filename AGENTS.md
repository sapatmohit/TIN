# TIN — Agent Architecture

TIN is built as a pipeline of specialized agents, each owning one responsibility.

## Agent 1: JD Parser Agent

**Role:** Understands the job description

**Input:** Raw JD text

**Output:** Structured `JobRequirements` object (required skills, preferred skills, seniority, experience range, domain, remote flag, embedding)

**Method:** Regex + keyword extraction + BGE embedding

---

## Agent 2: Embedder Agent

**Role:** Converts all candidate profiles into vectors

**Input:** List of candidate dicts + JobRequirements

**Output:** Candidate embeddings matrix (N × 1024)

**Method:** Rich profile text construction + BGE large batch encoding + Apple MPS acceleration

---

## Agent 3: FAISS Indexer Agent

**Role:** Fast first-stage recall

**Input:** Candidate embeddings matrix

**Output:** Top 200 candidate indices (~50ms)

**Method:** IVF FAISS index with L2 normalization

---

## Agent 4: Reranker Agent

**Role:** Precision second-stage ranking

**Input:** Top 200 candidates + JD text

**Output:** Reranked top 200 with cross-encoder scores

**Method:** BGE cross-encoder (sees JD + candidate together)

---

## Agent 5: Scorer Agent

**Role:** Multi-signal fusion and final ranking

**Input:** Reranked candidates + JobRequirements

**Output:** Final top 20 ranked shortlist CSV with explanations

**Method:** Weighted scoring formula + explanation generation

---

## Data Flow

```
┌─────────────┐     ┌─────────────┐     ┌──────────────┐
│  JD Parser  │────▶│  Embedder   │────▶│FAISS Indexer │
│   Agent 1   │     │   Agent 2   │     │   Agent 3    │
└─────────────┘     └─────────────┘     └──────┬───────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌──────────────┐
│   Scorer    │◀────│  Reranker   │◀────│  top 200     │
│   Agent 5   │     │   Agent 4   │     │  candidates  │
└─────────────┘     └─────────────┘     └──────────────┘
       │
       ▼
 Ranked CSV
```

## How to Extend

### Adding Social Footprint Agent (v2)

1. Create `pipeline/social_footprint.py` with a `SocialFootprintAgent` class
2. Implement LinkedIn / GitHub / Twitter profile scrapers
3. Add a `social_score` signal to `scorer.py` with an additional weight
4. Wire the new agent into `main.py` between the reranker and scorer stages

Each agent follows the same contract: `(input) → output`, making the pipeline easy to extend with new signals.

---

## Frontend (`frontend/`)

Built with **Next.js 14 + TypeScript + Tailwind CSS v3**. Dark/light mode with indigo/cyan design system.

### Quick Start

```bash
cd frontend
bun install      # Install dependencies
bun run dev      # Start dev server (default: http://localhost:3000)
```

### Prerequisites

- **Bun** (v1.3+) — package manager and runtime
- **FastAPI backend** running on `http://localhost:8000` (or set `NEXT_PUBLIC_API_URL`)

### Environment

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | FastAPI backend URL |

### API Client

The frontend calls `POST /rank` on the FastAPI backend. The API client lives in `src/lib/api.ts`. It sends a `RankRequest` body and returns a `RankResponse` with ranked candidates and per-stage timings.

### Design System

- **Dark-first** with `class`-based light mode toggle
- **Palette**: Indigo primary (#818cf8), Cyan accent (#22d3ee), Slate neutrals
- **Typography**: Inter (sans) + JetBrains Mono (data/tables)
- **Components**: Glassmorphism cards, animated progress steps, shimmer, slide-up

### Page Structure

```
src/app/page.tsx   — State owner: input / run / results / timing
├── Header         — Gradient bar + dark/light toggle
├── JDForm         — JD textarea + "Load Sample JD"
├── CandidatesUpload — JSON upload + paste + "Load Sample"
├── PipelineParams — top K / recall K sliders
├── RunButton      — CTA with animated progress steps
├── ResultsTable   — Ranked shortlist with score badges
├── TimingBreakdown — Per-stage horizontal bar chart
└── EmptyState     — Idle view before first run
```

### Build

```bash
bun run build      # Production build (no backend dependency)
bun run start      # Serve production build
```

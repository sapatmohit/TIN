import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / ".cache"

STAGE1_MODEL = os.getenv("STAGE1_MODEL", "BAAI/bge-large-en-v1.5")
STAGE2_MODEL = os.getenv("STAGE2_MODEL", "BAAI/bge-reranker-large")
DEVICE = os.getenv("DEVICE", "mps")

FAISS_INDEX_TYPE = "FlatIP"
STAGE1_RECALL_K = int(os.getenv("STAGE1_RECALL_K", "50"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "20"))
MIN_SCORE_CUTOFF = float(os.getenv("MIN_SCORE_CUTOFF", "0.30"))

DEFAULT_BATCH_SIZE = 64
RERANKER_BATCH_SIZE = 64

WEIGHTS = {
    "semantic_match": 0.40,
    "skills_overlap": 0.25,
    "career_signal": 0.20,
    "metadata_match": 0.10,
    "behavioral_signal": 0.05,
}

EXPERIENCE_SCORE_MAP = {
    "intern": 0.2,
    "entry": 0.4,
    "mid": 0.6,
    "senior": 0.8,
    "lead": 1.0,
}

OUTPUT_COLUMNS = [
    "rank",
    "candidate_id",
    "name",
    "final_score",
    "semantic_match",
    "skills_overlap",
    "career_signal",
    "metadata_match",
    "behavioral_signal",
    "top_matching_skills",
    "explanation",
]

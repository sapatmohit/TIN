import os
from typing import Optional

import numpy as np
import torch
from loguru import logger

from config import STAGE2_MODEL, DEVICE


WEIGHT_FILES = {"model.safetensors", "pytorch_model.bin", "model.onnx_data"}


def _is_model_available(model_name: str) -> bool:
    """Check if weight files are fully cached (>100MB and no incomplete downloads)."""
    cache_base = os.path.expanduser("~/.cache/huggingface/hub")
    safe_name = model_name.replace("/", "--")
    model_dir = os.path.join(cache_base, f"models--{safe_name}")
    if not os.path.exists(model_dir):
        logger.info(f"Model {model_name} not cached — will use fallback")
        return False
    for root, _, files in os.walk(model_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            if not os.path.isfile(fpath):
                continue
            if fname.endswith(".incomplete"):
                continue
            base = fname.replace(".incomplete", "")
            if base in WEIGHT_FILES or any(w in fname for w in WEIGHT_FILES):
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                if size_mb > 100:
                    logger.info(f"Found {fname} ({size_mb:.0f} MB) for {model_name}")
                    return True
    logger.info(f"No weight files cached for {model_name}")
    return False


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = STAGE2_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
        fallback_embedder=None,
    ):
        self.device = device or DEVICE
        self.batch_size = batch_size
        self.fallback_embedder = fallback_embedder
        self.model = None

        self._try_load_model(model_name)

    def _try_load_model(self, model_name: str):
        if not _is_model_available(model_name):
            logger.warning(
                f"Reranker model {model_name} not fully cached (~2GB download needed). "
                "Falling back to embedding-based reranking."
            )
            return

        try:
            logger.info(f"Loading reranker model: {model_name} on {self.device}")
            self.model = FlagReranker(model_name, use_fp16=True, device=self.device)
            logger.info("Reranker model loaded successfully")
        except Exception as e:
            logger.warning(f"Reranker load failed: {e}. Using fallback.")

    def is_available(self) -> bool:
        return self.model is not None

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 20,
    ) -> list[dict]:
        if not candidates:
            return []

        if self.is_available():
            return self._cross_encoder_rerank(query, candidates, top_k)
        elif self.fallback_embedder is not None:
            return self._cosine_rerank(query, candidates, top_k)
        else:
            logger.warning("No reranker available — returning candidates as-is")
            for i, c in enumerate(candidates[:top_k]):
                c["reranker_score"] = 0.5
                c["reranker_rank"] = i + 1
            return candidates[:top_k]

    def _cross_encoder_rerank(
        self, query: str, candidates: list[dict], top_k: int
    ) -> list[dict]:
        pairs = []
        for c in candidates:
            profile = self._build_profile(c)
            pairs.append((query, profile))

        all_scores = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            with torch.inference_mode():
                batch_scores = self.model.compute_score(batch)
            all_scores.extend(batch_scores)

        return self._finalize(candidates, all_scores, top_k)

    def _cosine_rerank(
        self, query: str, candidates: list[dict], top_k: int
    ) -> list[dict]:
        profiles = [self._build_profile(c) for c in candidates]
        candidate_embs = self.fallback_embedder.embed(profiles)
        query_emb = self.fallback_embedder.embed_text(query)

        q_norm = np.linalg.norm(query_emb)
        query_norm = query_emb / q_norm if q_norm > 0 else query_emb
        c_norms = np.linalg.norm(candidate_embs, axis=1, keepdims=True)
        c_norms = np.where(c_norms == 0, 1.0, c_norms)
        candidate_norms = candidate_embs / c_norms
        scores = (candidate_norms @ query_norm).tolist()

        return self._finalize(candidates, scores, top_k)

    def _build_profile(self, c: dict) -> str:
        title = c.get("title", "")
        skills = c.get("skills", [])
        if isinstance(skills, str):
            skills = [s.strip() for s in skills.replace(",", ";").split(";") if s.strip()]
        experience = c.get("experience", "")
        return (
            f"Title: {title}. "
            f"Skills: {', '.join(skills) if isinstance(skills, list) else skills}. "
            f"Experience: {experience}"
        )

    def _finalize(
        self, candidates: list[dict], scores: list[float], top_k: int
    ) -> list[dict]:
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        min_s = min(scores) if scores else 0
        max_s = max(scores) if scores else 1
        score_range = max_s - min_s if max_s != min_s else 1.0

        results = []
        for rank, (candidate, raw_score) in enumerate(scored[:top_k], 1):
            normalized = (raw_score - min_s) / score_range
            candidate = dict(candidate)
            candidate["reranker_score"] = round(float(normalized), 4)
            candidate["reranker_raw"] = round(float(raw_score), 4)
            candidate["reranker_rank"] = rank
            results.append(candidate)

        return results


try:
    from FlagEmbedding import FlagReranker
except ImportError:
    FlagReranker = None
    logger.debug("FlagReranker not available")

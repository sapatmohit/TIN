from typing import Optional

import torch
from FlagEmbedding import FlagReranker
from loguru import logger

from config import STAGE2_MODEL, DEVICE


class CrossEncoderReranker:
    def __init__(self, model_name: str = STAGE2_MODEL, device: Optional[str] = None):
        self.device = device or DEVICE
        logger.info(f"Loading reranker model: {model_name} on {self.device}")
        self.model = FlagReranker(model_name, use_fp16=True, device=self.device)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 20) -> list[dict]:
        pairs = []
        for c in candidates:
            profile = (
                f"Title: {c.get('title', '')}. "
                f"Skills: {', '.join(c.get('skills', []))}. "
                f"Experience: {c.get('experience', '')}"
            )
            pairs.append((query, profile))

        with torch.inference_mode():
            scores = self.model.compute_score(pairs)

        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank, (candidate, score) in enumerate(scored[:top_k], 1):
            candidate = dict(candidate)
            candidate["reranker_score"] = float(score)
            candidate["reranker_rank"] = rank
            results.append(candidate)

        return results

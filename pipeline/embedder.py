from typing import Optional

import numpy as np
import torch
from FlagEmbedding import FlagModel
from loguru import logger

from config import STAGE1_MODEL, DEVICE


class CandidateEmbedder:
    def __init__(self, model_name: str = STAGE1_MODEL, device: Optional[str] = None):
        self.device = device or DEVICE
        logger.info(f"Loading embedding model: {model_name} on {self.device}")
        self.model = FlagModel(
            model_name,
            query_instruction_for_retrieval="Represent this sentence for searching relevant candidates: ",
            use_fp16=True if self.device in ("cuda", "mps") else False,
            devices=[self.device] if self.device != "cpu" else None,
        )
        self.dimension = self.model.config.hidden_size

    def embed(self, texts: list[str]) -> np.ndarray:
        with torch.inference_mode():
            embeddings = self.model.encode(texts)
        return embeddings

    def build_profile_text(self, candidate: dict) -> str:
        parts = [
            f"Name: {candidate.get('name', '')}",
            f"Title: {candidate.get('title', '')}",
            f"Skills: {', '.join(candidate.get('skills', []))}",
            f"Experience: {candidate.get('experience', '')}",
            f"Education: {candidate.get('education', '')}",
        ]
        return "\n".join(parts)

    def embed_candidates(self, candidates: list[dict]) -> np.ndarray:
        texts = [self.build_profile_text(c) for c in candidates]
        return self.embed(texts)

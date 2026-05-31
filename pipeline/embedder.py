import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from FlagEmbedding import FlagModel
from loguru import logger

from config import STAGE1_MODEL, DEVICE


DEFAULT_FIELD_MAP: Dict[str, str] = {
    "name": "name",
    "title": "title",
    "skills": "skills",
    "experience": "experience",
    "education": "education",
    "location": "location",
    "remote": "remote",
}

CACHE_FILENAME = "candidate_embeddings.npy"
CACHE_META_FILENAME = "candidate_embedding_meta.json"


class CandidateEmbedder:
    def __init__(
        self,
        model_name: str = STAGE1_MODEL,
        device: Optional[str] = None,
        field_map: Optional[Dict[str, str]] = None,
        batch_size: int = 64,
        cache_dir: Optional[Path] = None,
    ):
        self.device = device or DEVICE
        self.field_map = field_map or DEFAULT_FIELD_MAP
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._model = None
        self.dimension = 0

    def _get_model(self) -> FlagModel:
        if self._model is None:
            logger.info(f"Loading embedding model: {STAGE1_MODEL} on {self.device}")
            self._model = FlagModel(
                STAGE1_MODEL,
                query_instruction_for_retrieval="Represent this sentence for searching relevant candidates: ",
                use_fp16=True if self.device in ("cuda", "mps") else False,
                devices=[self.device] if self.device != "cpu" else None,
            )
            self.dimension = self._model.model.config.hidden_size
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        model = self._get_model()
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            with torch.inference_mode():
                batch_emb = model.encode(batch)
            all_embeddings.append(batch_emb)
            logger.debug(f"  Embedded batch {i // self.batch_size + 1}/{(len(texts) - 1) // self.batch_size + 1}")
        return np.vstack(all_embeddings)

    def build_profile_text(self, candidate: dict) -> str:
        fm = self.field_map
        name = self._safe_get(candidate, fm.get("name", "name"), "")
        title = self._safe_get(candidate, fm.get("title", "title"), "")
        skills = self._safe_get(candidate, fm.get("skills", "skills"), [])
        if isinstance(skills, str):
            skills = [s.strip() for s in skills.replace(",", ";").split(";") if s.strip()]
        experience = self._safe_get(candidate, fm.get("experience", "experience"), "")
        education = self._safe_get(candidate, fm.get("education", "education"), "")
        location = self._safe_get(candidate, fm.get("location", "location"), "")
        remote = self._safe_get(candidate, fm.get("remote", "remote"), False)

        parts = [
            f"Name: {name}",
            f"Title: {title}",
            f"Skills: {', '.join(skills)}",
        ]
        if experience:
            parts.append(f"Experience: {experience}")
        if education:
            parts.append(f"Education: {education}")
        if location:
            parts.append(f"Location: {location}")
        if remote:
            parts.append("Remote: Yes")

        return "\n".join(parts)

    def embed_candidates(self, candidates: List[dict]) -> np.ndarray:
        if not candidates:
            logger.warning("No candidates to embed — returning empty array")
            return np.empty((0, self.dimension or 1024), dtype=np.float32)

        if self.cache_dir is not None:
            cached = self._load_from_cache(candidates)
            if cached is not None:
                return cached

        texts = [self.build_profile_text(c) for c in candidates]
        logger.info(f"Encoding {len(candidates)} candidates with BGE large...")
        embeddings = self.embed(texts)

        if self.cache_dir is not None:
            self._save_to_cache(candidates, embeddings)

        logger.info(f"Generated {embeddings.shape[0]} vectors x {embeddings.shape[1]} dim")
        return embeddings

    def embed_text(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(self.dimension or 1024, dtype=np.float32)
        return self.embed([text])[0]

    def _compute_cache_key(self, candidates: List[dict]) -> str:
        ids = [c.get("id", "") for c in candidates]
        return hashlib.md5("|".join(ids).encode()).hexdigest()

    def _load_from_cache(self, candidates: List[dict]) -> Optional[np.ndarray]:
        emb_path = self.cache_dir / CACHE_FILENAME
        meta_path = self.cache_dir / CACHE_META_FILENAME
        if not emb_path.exists() or not meta_path.exists():
            return None

        try:
            with open(meta_path) as f:
                meta = json.load(f)
            if meta.get("cache_key") != self._compute_cache_key(candidates):
                logger.info("Embedding cache invalidated — candidate pool changed")
                return None
            logger.info(f"Loading cached embeddings ({emb_path})")
            embeddings = np.load(emb_path)
            self.dimension = embeddings.shape[1]
            return embeddings
        except Exception as e:
            logger.warning(f"Failed to load embedding cache: {e}")
            return None

    def _save_to_cache(self, candidates: List[dict], embeddings: np.ndarray):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "cache_key": self._compute_cache_key(candidates),
            "num_candidates": len(candidates),
            "dimension": embeddings.shape[1],
        }
        meta_path = self.cache_dir / CACHE_META_FILENAME
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        emb_path = self.cache_dir / CACHE_FILENAME
        np.save(emb_path, embeddings)
        logger.info(f"Embeddings cached → {emb_path}")

    def _safe_get(self, candidate: dict, key: str, default=None):
        if key not in candidate:
            return default
        return candidate.get(key, default)

import faiss
import numpy as np
from loguru import logger

from config import FAISS_INDEX_TYPE


class FAISSIndexer:
    def __init__(self, dimension: int, index_type: str = FAISS_INDEX_TYPE):
        self.dimension = dimension
        self.index_type = index_type
        self.index = self._build_index()
        self.candidate_ids: list[str] = []

    @property
    def index_size(self) -> int:
        return self.index.ntotal if self.index else 0

    def _build_index(self) -> faiss.Index:
        if self.index_type.startswith("IVF"):
            nlist = max(1, min(100, int(self.dimension**0.5)))
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFFlat(
                quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT
            )
            index.nprobe = min(10, nlist)
            logger.debug(f"Built IVF index: d={self.dimension}, nlist={nlist}, nprobe={index.nprobe}")
            return index
        logger.info(f"Built FlatIP (exact) index: d={self.dimension}")
        return faiss.IndexFlatIP(self.dimension)

    def normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def fit(self, embeddings: np.ndarray, candidate_ids: list[str]):
        if len(embeddings) != len(candidate_ids):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) != candidate_ids count ({len(candidate_ids)})"
            )
        self.candidate_ids = candidate_ids
        normalized = self.normalize(embeddings)

        if "IVF" in self.index_type:
            min_required = getattr(self.index, "nlist", 1) * 39
            if len(embeddings) < min_required:
                logger.warning(
                    f"Only {len(embeddings)} vectors for IVF (need ~{min_required}). "
                    "Falling back to FlatIP exact search."
                )
                self.index = faiss.IndexFlatIP(self.dimension)
                self.index_type = "FlatIP"

        if hasattr(self.index, "train") and not self.index.is_trained:
            self.index.train(normalized)

        self.index.add(normalized)
        logger.info(
            f"FAISS index built: {self.index_size} vectors, "
            f"dimension {self.dimension}, type={self.index_type}"
        )

    def search(self, query_embedding: np.ndarray, k: int) -> tuple[list[str], list[float]]:
        if self.index_size == 0:
            return [], []

        actual_k = min(k, self.index_size)
        query_norm = self.normalize(query_embedding.reshape(1, -1))
        scores, indices = self.index.search(query_norm, actual_k)
        result_ids = [self.candidate_ids[i] for i in indices[0]]
        return result_ids, scores[0].tolist()

    def reset(self):
        self.index.reset()
        self.candidate_ids = []
        logger.info("FAISS index reset")

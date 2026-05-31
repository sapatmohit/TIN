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

    def _build_index(self) -> faiss.Index:
        if self.index_type == "IVF":
            nlist = min(100, int(self.dimension**0.5))
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            index.nprobe = min(10, nlist)
            return index
        index = faiss.IndexFlatIP(self.dimension)
        return index

    def normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def fit(self, embeddings: np.ndarray, candidate_ids: list[str]):
        self.candidate_ids = candidate_ids
        normalized = self.normalize(embeddings)
        if not self.index.is_trained and hasattr(self.index, "train"):
            self.index.train(normalized)
        self.index.add(normalized)
        logger.info(f"FAISS index built: {len(candidate_ids)} vectors, dimension {self.dimension}")

    def search(self, query_embedding: np.ndarray, k: int) -> tuple[list[str], list[float]]:
        query_norm = self.normalize(query_embedding.reshape(1, -1))
        scores, indices = self.index.search(query_norm, k)
        result_ids = [self.candidate_ids[i] for i in indices[0]]
        return result_ids, scores[0].tolist()

"""FAISS index wrapper — build, save, load, and query approximate nearest-neighbor indices."""

import pickle
from pathlib import Path

import faiss
import numpy as np


class FaissIndex:
    def __init__(self, dim: int, metric: str = "cosine"):
        if metric == "cosine":
            self.index = faiss.IndexFlatIP(dim)
        else:
            self.index = faiss.IndexFlatL2(dim)
        self.metadata: list = []

    def add(self, vectors: np.ndarray, metadata: list) -> None:
        assert vectors.shape[0] == len(metadata)
        self.index.add(vectors.astype(np.float32))
        self.metadata.extend(metadata)

    def search(self, query: np.ndarray, k: int = 10) -> tuple[np.ndarray, list]:
        scores, indices = self.index.search(query.astype(np.float32), k)
        meta = [[self.metadata[i] for i in row] for row in indices]
        return scores, meta

    def save(self, path: str | Path) -> None:
        path = Path(path)
        faiss.write_index(self.index, str(path.with_suffix(".faiss")))
        with open(path.with_suffix(".meta.pkl"), "wb") as f:
            pickle.dump(self.metadata, f)

    @classmethod
    def load(cls, path: str | Path) -> "FaissIndex":
        path = Path(path)
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path.with_suffix(".faiss")))
        with open(path.with_suffix(".meta.pkl"), "rb") as f:
            obj.metadata = pickle.load(f)
        return obj

"""Dual-index retriever — fuses global CLIP scores with patch-level scores."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from imagedetective.embeddings.clip_encoder import CLIPEncoder
from imagedetective.embeddings.patch_encoder import PatchEncoder
from imagedetective.indexing.faiss_index import FaissIndex


@dataclass
class SearchResult:
    image_id: str
    global_score: float
    patch_score: float
    fused_score: float
    top_patches: list[int]  # patch indices that contributed most


class Retriever:
    def __init__(
        self,
        global_index: FaissIndex,
        patch_index: FaissIndex,
        clip_encoder: CLIPEncoder,
        patch_encoder: PatchEncoder,
        alpha: float = 0.7,
    ):
        self.global_index = global_index
        self.patch_index = patch_index
        self.clip = clip_encoder
        self.patch_enc = patch_encoder
        self.alpha = alpha  # weight for global score; (1-alpha) for patch

    def search_by_text(self, query: str, k: int = 10) -> list[SearchResult]:
        q_emb = self.clip.encode_texts([query]).numpy()
        return self._search(q_emb, k)

    def search_by_image(self, image: Image.Image, k: int = 10) -> list[SearchResult]:
        q_emb = self.clip.encode_images([image]).numpy()
        return self._search(q_emb, k)

    def _search(self, global_query: np.ndarray, k: int) -> list[SearchResult]:
        g_scores, g_meta = self.global_index.search(global_query, k * 2)
        n_patches = min(k * 100, self.patch_index.index.ntotal)
        p_scores, p_meta = self.patch_index.search(global_query, n_patches)

        # build patch score lookup: image_id -> max patch score
        patch_lookup: dict[str, tuple[float, list[int]]] = {}
        for score_row, meta_row in zip(p_scores, p_meta):
            for score, meta in zip(score_row, meta_row):
                img_id = meta["image_id"]
                patch_idx = meta["patch_idx"]
                if img_id not in patch_lookup or score > patch_lookup[img_id][0]:
                    patch_lookup[img_id] = (float(score), [patch_idx])

        results = []
        for score_row, meta_row in zip(g_scores, g_meta):
            for g_score, meta in zip(score_row, meta_row):
                img_id = meta if isinstance(meta, str) else meta["image_id"]
                p_score, top_patches = patch_lookup.get(img_id, (0.0, []))
                fused = self.alpha * float(g_score) + (1 - self.alpha) * p_score
                results.append(SearchResult(img_id, float(g_score), p_score, fused, top_patches))

        results.sort(key=lambda r: r.fused_score, reverse=True)
        return results[:k]

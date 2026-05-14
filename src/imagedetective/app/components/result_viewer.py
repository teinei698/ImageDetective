"""Result grid component — displays SearchResult list with images and scores."""

from __future__ import annotations

import numpy as np
from PIL import Image
import streamlit as st

from imagedetective.retrieval.retriever import SearchResult

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _tensor_to_pil(chw: np.ndarray) -> Image.Image:
    img = chw * _CLIP_STD[:, None, None] + _CLIP_MEAN[:, None, None]
    img = (img * 255).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(img)


def _load_image(image_id: str, tensors: np.memmap) -> Image.Image | None:
    """Parse index from image_id string and load from memmap."""
    try:
        parts = image_id.split("_")
        if parts[0] == "idx":
            # legacy format: "idx_42_label_3"
            idx = int(parts[1])
        else:
            # HuggingFace format: "cifar10_train_000042"
            idx = int(parts[-1])
        if idx >= len(tensors):
            return None
        return _tensor_to_pil(tensors[idx])
    except (ValueError, IndexError):
        return None


def render_results(
    results: list[SearchResult],
    tensors: np.memmap,
    patch_available: bool,
    cols: int = 4,
) -> None:
    if not results:
        st.info("No results — try a different query.")
        return

    st.markdown(f"**{len(results)} results**")
    columns = st.columns(cols)

    for i, r in enumerate(results):
        with columns[i % cols]:
            img = _load_image(r.image_id, tensors)
            if img:
                st.image(img, use_container_width=True)
            else:
                st.caption(f"[image not found: {r.image_id}]")

            score_lines = [f"Global: `{r.global_score:.3f}`"]
            if patch_available:
                score_lines.append(f"Patch: `{r.patch_score:.3f}`")
                score_lines.append(f"Fused: `{r.fused_score:.3f}`")
            st.caption("  \n".join(score_lines))

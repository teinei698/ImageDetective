"""ImageDetective — Streamlit app entry point."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st

from imagedetective.app.components.result_viewer import render_results
from imagedetective.app.components.search_box import render_search_box
from imagedetective.embeddings.clip_encoder import CLIPEncoder
from imagedetective.embeddings.patch_encoder import PatchEncoder
from imagedetective.indexing.faiss_index import FaissIndex
from imagedetective.retrieval.retriever import Retriever

# --- Paths (anchored to project root, not CWD, so Streamlit's working dir doesn't matter) ---

_PROJECT_ROOT = Path(__file__).parents[3]  # src/imagedetective/app/main.py -> project root
_DATA = _PROJECT_ROOT / "data"
_GLOBAL_INDEX = _DATA / "indices" / "cifar10_index"
_PATCH_INDEX = _DATA / "indices" / "cifar10_patch_index"
_TENSOR_FILE = _DATA / "processed" / "cifar10_train_tensors.npy"
_META_FILE = _DATA / "processed" / "cifar10_train_meta.json"

# -----------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading CLIP model…")
def _load_clip() -> CLIPEncoder:
    return CLIPEncoder()


@st.cache_resource(show_spinner="Loading patch encoder…")
def _load_patch_enc() -> PatchEncoder:
    return PatchEncoder()


@st.cache_resource(show_spinner="Loading global index…")
def _load_global_index() -> FaissIndex | None:
    if not _GLOBAL_INDEX.with_suffix(".faiss").exists():
        return None
    return FaissIndex.load(_GLOBAL_INDEX)


@st.cache_resource(show_spinner="Loading patch index…")
def _load_patch_index() -> FaissIndex | None:
    if not _PATCH_INDEX.with_suffix(".faiss").exists():
        return None
    return FaissIndex.load(_PATCH_INDEX)


@st.cache_resource(show_spinner="Loading image tensors…")
def _load_tensors() -> tuple[np.memmap | None, dict | None]:
    if not _TENSOR_FILE.exists() or not _META_FILE.exists():
        return None, None
    with open(_META_FILE) as f:
        meta = json.load(f)
    tensors = np.memmap(str(_TENSOR_FILE), dtype="float32", mode="r",
                        shape=tuple(meta["shape"]))
    return tensors, meta


# -----------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="ImageDetective", page_icon="🔍", layout="wide")

    st.title("ImageDetective")
    st.caption("Got a clue? ImageDetective can find the picture.")

    # Sidebar -----------------------------------------------------------------
    with st.sidebar:
        st.header("Settings")
        k = st.slider("Results to return", 4, 20, 8, step=4)
        alpha = st.slider(
            "Global vs patch weight (α)",
            0.0, 1.0, 0.7, step=0.05,
            help="1.0 = global CLIP only, 0.0 = patch only",
        )
        st.divider()
        st.caption("Run `build_index.py` for the global index and "
                   "`build_patch_index.py` for the patch index.")

    # Load resources ----------------------------------------------------------
    global_index = _load_global_index()
    patch_index = _load_patch_index()
    tensors, meta = _load_tensors()

    if global_index is None:
        st.error(
            "Global index not found. "
            "Run `uv run python scripts/build_index.py` first."
        )
        return

    if tensors is None:
        st.error(
            "Image tensors not found. "
            "Run `uv run python scripts/preprocess.py` first."
        )
        return

    clip = _load_clip()
    patch_enc = _load_patch_enc()
    patch_available = patch_index is not None

    retriever = Retriever(
        global_index=global_index,
        patch_index=patch_index if patch_available else global_index,
        clip_encoder=clip,
        patch_encoder=patch_enc,
        alpha=1.0 if not patch_available else alpha,
    )

    if not patch_available:
        st.info(
            "Patch index not found — running global CLIP search only. "
            "Run `uv run python scripts/build_patch_index.py` to enable patch-level matching."
        )

    # Search ------------------------------------------------------------------
    mode, query = render_search_box()

    if query is not None:
        with st.spinner("Searching…"):
            if mode == "text":
                results = retriever.search_by_text(query, k=k)
            else:
                results = retriever.search_by_image(query, k=k)

        render_results(results, tensors, patch_available=patch_available)


if __name__ == "__main__":
    main()

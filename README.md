# ImageDetective

> Got a clue? ImageDetective can find the picture.

Describe what you're looking for, upload an image, or search by visual details. ImageDetective connects text and images through foundation models, combining **global semantic search** with **patch-level matching** for smarter and more explainable retrieval.

---

## How It Works

```
User query (through text or image)
       │
       ▼
CLIP encodes query → 512-d vector
       │
       ├── Global Index → Top-K globally similar images
       │
       └── Patch Index  → Top-K locally similar patches
              │
              ▼
       α × global_score + (1-α) × patch_score
              │
              ▼
         Final ranked results
```

The α slider will be for you to tune how much weight to give global vs. patch matching dynamically.

---


## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

Here is the instruction:

```bash
# Install all dependencies
uv sync

# Install with dev tools (linting, testing, notebooks)
uv sync --extra dev

# For GPU-accelerated FAISS
uv sync --extra gpu
```

---

## Quick Start

1. Install dependencies:
```bash
uv sync
```

2. Build the global index:

```bash
uv run python scripts/build_index.py
```

### 3. Build the patch index

```bash
uv run python scripts/build_patch_index.py
```

Then app will open at `http://localhost:8501`.

---

## Dependencies

Managed with [uv](https://docs.astral.sh/uv/). Core stack:

Package and its Role:

`open-clip-torch` ->CLIP embeddings (text + image) 
`timm` -> Patch level ViT feature extraction 
`faiss-cpu` -> Approximate nearest neighbor search 
`transformers` -> HuggingFace model hub access
`streamlit` -> Interactive web UI 
`fastapi` -> REST API backend 

---

## Docs

- [Project Proposal](docs/proposal.html)
- [Development Workflow](docs/workflow.html)

---

## Team

Work is divided across:
Embeddings and models — CLIP encoder, patch extractor
Backend and indexing — FAISS pipeline, retrieval logic, FastAPI
Frontend — Streamlit UI, result visualization
Evaluation and presentation — metrics, demo, poster

---

## Demo

To run the demo locally:

```bash
# 1. Install dependencies
uv sync

# 2. Build indices 
uv run python scripts/preprocess.py
uv run python scripts/build_index.py
uv run python scripts/build_patch_index.py

# 3. Start the app
uv run streamlit run src/imagedetective/app/main.py
```

Then open `http://localhost:8501` in your browser.

Two options are searching through text and searching through images

Dynamic tuning functions include the number of result to return, and Global vs patch weight where 1.0 means global only, and 0 means local only. Our suggested value is 0.7.

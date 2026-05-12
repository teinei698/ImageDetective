# ImageDetective

> Got a clue? ImageDetective can find the picture.

Describe what you're looking for, upload an image, or search by visual details. ImageDetective connects text and images through foundation models, combining **global semantic search** with **patch-level matching** for smarter and more explainable retrieval.

---

## Features

- **Text → Image retrieval** — describe what you want in plain English
- **Image → Image similarity** — upload an image, find visually similar ones
- **Patch-level matching** — region-aware search highlights *why* a result matched
- **Explainable results** — see which image patches drove the match
- **Interactive UI** — Streamlit web app with FastAPI backend

---

## Project Structure

```
imagedetective/
├── docs/                    # Proposal and workflow documentation
│   ├── proposal.html
│   └── workflow.html
├── src/imagedetective/
│   ├── embeddings/          # CLIP global + patch-level encoders
│   ├── indexing/            # FAISS index management
│   ├── retrieval/           # Search and re-ranking logic
│   └── app/                 # Streamlit UI + FastAPI endpoints
├── notebooks/               # Exploration and evaluation notebooks
├── tests/                   # Unit and integration tests
├── data/                    # Datasets (excluded from git)
└── scripts/                 # Utility scripts (indexing, evaluation)
```

---

## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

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

```bash
# Launch the Streamlit UI
uv run streamlit run src/imagedetective/app/main.py

# Or start the FastAPI backend
uv run uvicorn imagedetective.app.main:app --reload
```

---

## Dependencies

Managed via [uv](https://docs.astral.sh/uv/). Core stack:

| Package | Role |
|---|---|
| `open-clip-torch` | CLIP embeddings (text + image) |
| `timm` | Patch-level ViT feature extraction |
| `faiss-cpu` | Approximate nearest-neighbor search |
| `transformers` | HuggingFace model hub access |
| `streamlit` | Interactive web UI |
| `fastapi` | REST API backend |

See `pyproject.toml` for the full pinned dependency list.

---

## Docs

- [Project Proposal](docs/proposal.html)
- [Development Workflow](docs/workflow.html)

---

## Team

Work is divided across:
- **Embeddings & models** — CLIP encoder, patch extractor
- **Backend & indexing** — FAISS pipeline, retrieval logic, FastAPI
- **Frontend** — Streamlit UI, result visualization
- **Evaluation & presentation** — metrics, demo, poster

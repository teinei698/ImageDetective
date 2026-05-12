"""Tests for CLIPEncoder — shape, normalization, batch consistency, cross-modal alignment."""

import numpy as np
import pytest
import torch
from PIL import Image

from imagedetective.embeddings.clip_encoder import CLIPEncoder

# Shared encoder across all tests (model loads once per session)
@pytest.fixture(scope="session")
def encoder():
    return CLIPEncoder()


def _solid_image(r: int, g: int, b: int, size: int = 64) -> Image.Image:
    return Image.new("RGB", (size, size), color=(r, g, b))


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

def test_encode_images_shape(encoder):
    imgs = [_solid_image(255, 0, 0), _solid_image(0, 255, 0), _solid_image(0, 0, 255)]
    out = encoder.encode_images(imgs)
    assert out.shape == (3, encoder.embed_dim), f"Expected (3, {encoder.embed_dim}), got {out.shape}"


def test_encode_texts_shape(encoder):
    texts = ["a red square", "a green square", "a blue square"]
    out = encoder.encode_texts(texts)
    assert out.shape == (3, encoder.embed_dim), f"Expected (3, {encoder.embed_dim}), got {out.shape}"


def test_single_image_shape(encoder):
    out = encoder.encode_images([_solid_image(128, 128, 128)])
    assert out.shape == (1, encoder.embed_dim)


def test_single_text_shape(encoder):
    out = encoder.encode_texts(["a photo of a cat"])
    assert out.shape == (1, encoder.embed_dim)


# ---------------------------------------------------------------------------
# L2 normalization
# ---------------------------------------------------------------------------

def test_image_embeddings_are_unit_norm(encoder):
    imgs = [_solid_image(255, 0, 0), _solid_image(0, 0, 255)]
    out = encoder.encode_images(imgs)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(len(imgs)), atol=1e-5), f"Norms not 1.0: {norms}"


def test_text_embeddings_are_unit_norm(encoder):
    texts = ["a cat", "a dog", "a red sports car"]
    out = encoder.encode_texts(texts)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(len(texts)), atol=1e-5), f"Norms not 1.0: {norms}"


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

def test_output_is_cpu_tensor(encoder):
    out = encoder.encode_images([_solid_image(0, 0, 0)])
    assert out.device.type == "cpu"
    assert isinstance(out, torch.Tensor)


def test_output_dtype_is_float(encoder):
    out = encoder.encode_texts(["hello world"])
    assert out.dtype in (torch.float16, torch.float32, torch.bfloat16)


# ---------------------------------------------------------------------------
# Batch consistency — single vs batch should give identical results
# ---------------------------------------------------------------------------

def test_batch_vs_single_image_consistency(encoder):
    red = _solid_image(200, 50, 50)
    blue = _solid_image(50, 50, 200)
    batch_out = encoder.encode_images([red, blue])
    single_red = encoder.encode_images([red])
    single_blue = encoder.encode_images([blue])
    assert torch.allclose(batch_out[0], single_red[0], atol=1e-4), "Batch[0] != single red"
    assert torch.allclose(batch_out[1], single_blue[0], atol=1e-4), "Batch[1] != single blue"


def test_batch_vs_single_text_consistency(encoder):
    texts = ["a cat", "a dog"]
    batch_out = encoder.encode_texts(texts)
    for i, t in enumerate(texts):
        single = encoder.encode_texts([t])
        assert torch.allclose(batch_out[i], single[0], atol=1e-4), f"Batch[{i}] != single '{t}'"


# ---------------------------------------------------------------------------
# Determinism — same input produces same output
# ---------------------------------------------------------------------------

def test_image_encoding_is_deterministic(encoder):
    img = _solid_image(100, 150, 200)
    out1 = encoder.encode_images([img])
    out2 = encoder.encode_images([img])
    assert torch.allclose(out1, out2, atol=1e-6)


def test_text_encoding_is_deterministic(encoder):
    text = ["a photo of a mountain"]
    out1 = encoder.encode_texts(text)
    out2 = encoder.encode_texts(text)
    assert torch.allclose(out1, out2, atol=1e-6)


# ---------------------------------------------------------------------------
# Cross-modal alignment — CLIP semantics
# ---------------------------------------------------------------------------

def test_similarity_matrix_shape(encoder):
    imgs = [_solid_image(255, 0, 0), _solid_image(0, 0, 255)]
    texts = ["red", "blue", "green"]
    img_embs = encoder.encode_images(imgs)
    txt_embs = encoder.encode_texts(texts)
    sim = encoder.similarity(img_embs, txt_embs)
    assert sim.shape == (2, 3)


def test_similarity_values_in_valid_range(encoder):
    imgs = [_solid_image(255, 0, 0)]
    texts = ["a red image", "a blue image"]
    img_embs = encoder.encode_images(imgs)
    txt_embs = encoder.encode_texts(texts)
    sim = encoder.similarity(img_embs, txt_embs)
    # cosine similarity of unit vectors is in [-1, 1]
    assert sim.min() >= -1.01 and sim.max() <= 1.01


def test_text_image_cosine_similarity_positive(encoder):
    """Matching text-image pairs should have positive similarity."""
    img = _solid_image(255, 50, 50)
    img_emb = encoder.encode_images([img])
    txt_emb = encoder.encode_texts(["a red image"])
    sim = encoder.similarity(img_emb, txt_emb)
    assert sim.item() > 0, f"Expected positive similarity for red image + 'red image', got {sim.item():.4f}"


def test_self_similarity_is_one(encoder):
    """An embedding compared against itself must be 1.0."""
    texts = ["a photo of a dog"]
    emb = encoder.encode_texts(texts)
    sim = encoder.similarity(emb, emb)
    assert torch.allclose(sim, torch.ones(1, 1), atol=1e-5)

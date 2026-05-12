"""
Quick end-to-end validation of CLIPEncoder.
Prints a human-readable report — no test framework needed.

Usage:
    uv run python scripts/validate_encoder.py
"""

import sys
import torch
from PIL import Image, ImageDraw
from imagedetective.embeddings.clip_encoder import CLIPEncoder

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"


def solid(r, g, b, size=64):
    return Image.new("RGB", (size, size), (r, g, b))


def labeled_image(text: str, bg: tuple, size: int = 64) -> Image.Image:
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    draw.text((4, 24), text, fill=(255, 255, 255))
    return img


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = PASS if condition else FAIL
    msg = f"  {status}  {label}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    return condition


def main():
    print("\n─── ImageDetective · CLIPEncoder Validation ───\n")
    failures = 0

    print("Loading CLIPEncoder (ViT-B-32) ...")
    enc = CLIPEncoder()
    print(f"  Device: {enc.device}  |  Embed dim: {enc.embed_dim}\n")

    # ── Shape checks ──────────────────────────────────────────
    print("[ Shape checks ]")
    imgs = [solid(255, 0, 0), solid(0, 255, 0), solid(0, 0, 255)]
    img_embs = enc.encode_images(imgs)
    failures += not check("image batch shape == (3, embed_dim)",
                          img_embs.shape == (3, enc.embed_dim),
                          str(img_embs.shape))

    texts = ["a red square", "a green square", "a blue square"]
    txt_embs = enc.encode_texts(texts)
    failures += not check("text batch shape == (3, embed_dim)",
                          txt_embs.shape == (3, enc.embed_dim),
                          str(txt_embs.shape))

    # ── Normalization ─────────────────────────────────────────
    print("\n[ Normalization checks ]")
    img_norms = img_embs.norm(dim=-1)
    txt_norms = txt_embs.norm(dim=-1)
    failures += not check("image embeddings are unit-norm",
                          torch.allclose(img_norms, torch.ones(3), atol=1e-5),
                          f"norms={img_norms.tolist()}")
    failures += not check("text embeddings are unit-norm",
                          torch.allclose(txt_norms, torch.ones(3), atol=1e-5),
                          f"norms={txt_norms.tolist()}")

    # ── Determinism ───────────────────────────────────────────
    print("\n[ Determinism checks ]")
    img2 = enc.encode_images(imgs)
    failures += not check("image encoding is deterministic",
                          torch.allclose(img_embs, img2, atol=1e-6))
    txt2 = enc.encode_texts(texts)
    failures += not check("text encoding is deterministic",
                          torch.allclose(txt_embs, txt2, atol=1e-6))

    # ── Similarity matrix ─────────────────────────────────────
    print("\n[ Similarity matrix ]")
    sim = enc.similarity(img_embs, txt_embs)  # (3 images, 3 texts)
    failures += not check("similarity matrix shape == (3, 3)",
                          sim.shape == (3, 3), str(sim.shape))
    failures += not check("self-similarity == 1.0 for unit vectors",
                          torch.allclose(enc.similarity(img_embs[:1], img_embs[:1]),
                                         torch.ones(1, 1), atol=1e-5))

    print("\n  Similarity matrix (rows=images, cols=texts):")
    header = "            " + "  ".join(f"{t[:12]:>12}" for t in texts)
    print(f"  {header}")
    colors = ["red  ", "green", "blue "]
    for i, row in enumerate(sim):
        vals = "  ".join(f"{v:12.4f}" for v in row)
        print(f"  {colors[i]}    {vals}")

    # ── Cross-modal alignment ─────────────────────────────────
    print("\n[ Cross-modal alignment ]")
    for i, color in enumerate(["red", "green", "blue"]):
        best_idx = sim[i].argmax().item()
        expected_text = f"a {color} square"
        actual_text = texts[best_idx]
        failures += not check(
            f"{color} image → top text match is '{expected_text}'",
            actual_text == expected_text,
            f"got '{actual_text}' (score={sim[i, best_idx]:.4f})"
        )

    # ── Summary ───────────────────────────────────────────────
    total = 13
    passed = total - failures
    print(f"\n─── {passed}/{total} checks passed", end="  ")
    if failures == 0:
        print("All good! ✓ ───\n")
    else:
        print(f"({failures} failed) ───\n")
        sys.exit(1)


if __name__ == "__main__":
    main()

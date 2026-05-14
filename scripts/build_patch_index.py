"""Build a patch-level FAISS index from SAM2 segments encoded with CLIP.

Each image is segmented by SAM2 (MPS-compatible); each crop is encoded by
CLIP so the patch index lives in the same embedding space as the global index.

Usage:
    uv run python scripts/build_patch_index.py
    uv run python scripts/build_patch_index.py --max_images 200 --max_segs 10
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from imagedetective.embeddings.clip_encoder import CLIPEncoder
from imagedetective.indexing.faiss_index import FaissIndex
from imagedetective.segmentation.sam_segmenter import SAM2Segmenter

CONFIG = {
    "tensor_file": "data/processed/cifar10_train_tensors.npy",
    "meta_file": "data/processed/cifar10_train_meta.json",
    "output": "data/indices/cifar10_patch_index",
    "sam_model_path": "models/sam2.1_hiera_small.pt",
    "sam_config": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "max_images": 10000,
    "max_segs": 15,
    "batch_size": 16,
    # Looser thresholds needed for CIFAR-10: images are 32x32 upsampled to
    # 224x224, so edges are blurry and default thresholds (0.88/0.95) yield 0 masks.
    "pred_iou_thresh": 0.5,
    "stability_score_thresh": 0.5,
    "points_per_side": 8,
}

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def tensor_to_pil(chw: np.ndarray) -> Image.Image:
    """Denormalize a CLIP-normalized CHW float32 array to a PIL RGB image."""
    img = chw * _CLIP_STD[:, None, None] + _CLIP_MEAN[:, None, None]
    img = (img * 255).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(img)


def build(cfg: dict) -> None:
    with open(cfg["meta_file"]) as f:
        meta = json.load(f)

    n = min(cfg["max_images"], meta["n"])
    tensors = np.memmap(cfg["tensor_file"], dtype="float32", mode="r",
                        shape=tuple(meta["shape"]))
    image_ids: list[str] = meta["image_ids"]

    print("Loading CLIP encoder…")
    clip = CLIPEncoder()

    print("Loading SAM2 segmenter…")
    segmenter = SAM2Segmenter(
        model_path=cfg["sam_model_path"],
        config=cfg["sam_config"],
        points_per_side=cfg["points_per_side"],
        pred_iou_thresh=cfg["pred_iou_thresh"],
        stability_score_thresh=cfg["stability_score_thresh"],
    )

    index = FaissIndex(dim=clip.embed_dim, metric="cosine")
    total_segs = 0

    print(f"Processing {n} images…")
    for i in tqdm(range(n)):
        img_id = image_ids[i] if i < len(image_ids) else f"idx_{i}"
        pil = tensor_to_pil(tensors[i])

        try:
            segments = segmenter.segment_image(pil, num_segments=cfg["max_segs"])
        except RuntimeError:
            continue

        crops = [crop.convert("RGB") for _, crop in segments]
        if not crops:
            continue

        # encode in batches so MPS doesn't OOM on wide images
        embs_list = []
        bs = cfg["batch_size"]
        for j in range(0, len(crops), bs):
            embs_list.append(clip.encode_images(crops[j : j + bs]).numpy())

        embs = np.concatenate(embs_list, axis=0)

        meta_rows = [{"image_id": img_id, "patch_idx": k} for k in range(len(embs))]
        index.add(embs, meta_rows)
        total_segs += len(embs)

    if total_segs == 0:
        print("No segments were produced — check SAM model path.")
        return

    print(f"Total segments indexed: {total_segs}")
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    index.save(out)
    print(f"Saved patch index → {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor_file", default=CONFIG["tensor_file"])
    parser.add_argument("--meta_file", default=CONFIG["meta_file"])
    parser.add_argument("--output", default=CONFIG["output"])
    parser.add_argument("--sam_model_path", default=CONFIG["sam_model_path"])
    parser.add_argument("--sam_config", default=CONFIG["sam_config"])
    parser.add_argument("--pred_iou_thresh", type=float, default=CONFIG["pred_iou_thresh"])
    parser.add_argument("--stability_score_thresh", type=float, default=CONFIG["stability_score_thresh"])
    parser.add_argument("--points_per_side", type=int, default=CONFIG["points_per_side"])
    parser.add_argument("--max_images", type=int, default=CONFIG["max_images"])
    parser.add_argument("--max_segs", type=int, default=CONFIG["max_segs"])
    parser.add_argument("--batch_size", type=int, default=CONFIG["batch_size"])
    args = parser.parse_args()
    build(vars(args))


if __name__ == "__main__":
    main()

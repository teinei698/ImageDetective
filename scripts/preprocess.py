"""
Download CIFAR-10 or CIFAR-100 via HuggingFace datasets, preprocess each image
(resize → normalize), and save the tensor cache to data/processed/.

Memory strategy: numpy memmap writes each tensor directly to disk one-at-a-time.
RAM usage is O(1) regardless of dataset size — safe on any machine.

Output files per split:
    {dataset}_{split}_tensors.npy  — memmap array, shape (N, 3, 224, 224) float32
    {dataset}_{split}_meta.json    — labels, image_ids, shape, dtype
    {dataset}_classes.txt          — class index → name mapping

Usage:
    uv run python scripts/preprocess.py                   # CIFAR-10, both splits
    uv run python scripts/preprocess.py --dataset cifar100
    uv run python scripts/preprocess.py --dataset cifar10 --split test
"""

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# CLIP-style normalization (ImageNet stats used by OpenCLIP)
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711]),
])

DATASET_MAP = {
    "cifar10": "uoft-cs/cifar10",
    "cifar100": "uoft-cs/cifar100",
}

LABEL_FIELD = {
    "cifar10": "label",
    "cifar100": "fine_label",
}

IMAGE_SHAPE = (3, 224, 224)


def preprocess_split(dataset_name: str, split: str, out_dir: Path) -> None:
    hf_name = DATASET_MAP[dataset_name]
    print(f"Loading {hf_name} / {split} ...")
    ds = load_dataset(hf_name, split=split)
    n = len(ds)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-allocate a memory-mapped file on disk — never holds more than one
    # image tensor in RAM at a time, so memory usage is constant.
    tensor_path = out_dir / f"{dataset_name}_{split}_tensors.npy"
    mmap = np.memmap(str(tensor_path), dtype="float32", mode="w+", shape=(n, *IMAGE_SHAPE))

    labels, image_ids = [], []

    for idx, sample in enumerate(tqdm(ds, desc=f"Processing {split}", unit="img")):
        img = sample["img"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        mmap[idx] = PREPROCESS(img).numpy()
        labels.append(sample[LABEL_FIELD[dataset_name]])
        image_ids.append(f"{dataset_name}_{split}_{idx:06d}")

    del mmap  # flushes write buffer to disk

    # Save metadata alongside the tensor file
    meta = {
        "n": n,
        "shape": [n, *IMAGE_SHAPE],
        "dtype": "float32",
        "labels": labels,
        "image_ids": image_ids,
    }
    meta_path = out_dir / f"{dataset_name}_{split}_meta.json"
    meta_path.write_text(json.dumps(meta))

    print(f"Saved {n} images → {tensor_path}  ({tensor_path.stat().st_size / 1e9:.2f} GB)")
    print(f"Metadata  → {meta_path}")

    # Save class names once per dataset
    label_feat = ds.features[LABEL_FIELD[dataset_name]]
    if hasattr(label_feat, "names"):
        names_path = out_dir / f"{dataset_name}_classes.txt"
        names_path.write_text("\n".join(label_feat.names))
        print(f"Classes   → {names_path}")


def load_split(dataset_name: str, split: str, out_dir: Path):
    """Load a preprocessed split back as a read-only memmap + metadata.

    Returns:
        tensors  : np.memmap of shape (N, 3, 224, 224) — lazy, no RAM spike
        metadata : dict with keys 'labels', 'image_ids', 'n'
    """
    tensor_path = out_dir / f"{dataset_name}_{split}_tensors.npy"
    meta_path = out_dir / f"{dataset_name}_{split}_meta.json"

    if not tensor_path.exists():
        raise FileNotFoundError(f"Run preprocess.py first. Missing: {tensor_path}")

    meta = json.loads(meta_path.read_text())
    tensors = np.memmap(str(tensor_path), dtype="float32", mode="r",
                        shape=tuple(meta["shape"]))
    return tensors, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess CIFAR dataset")
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--out-dir", default="data/processed", type=Path)
    args = parser.parse_args()

    splits = ["train", "test"] if args.split == "all" else [args.split]
    for split in splits:
        preprocess_split(args.dataset, split, args.out_dir)


if __name__ == "__main__":
    main()

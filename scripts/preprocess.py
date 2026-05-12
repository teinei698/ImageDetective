"""
Download CIFAR-10 or CIFAR-100 via HuggingFace datasets, preprocess each image
(resize → normalize), and save the tensor cache to data/processed/.

Usage:
    uv run python scripts/preprocess.py                  # CIFAR-10 (default)
    uv run python scripts/preprocess.py --dataset cifar100
    uv run python scripts/preprocess.py --dataset cifar10 --split test
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ImageNet-style normalization (matches CLIP preprocessing)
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


def preprocess_split(dataset_name: str, split: str, out_dir: Path) -> None:
    hf_name = DATASET_MAP[dataset_name]
    print(f"Loading {hf_name} / {split} ...")
    ds = load_dataset(hf_name, split=split)

    tensors, labels, image_ids = [], [], []

    for idx, sample in enumerate(tqdm(ds, desc=f"Processing {split}")):
        img = sample["img"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        tensors.append(PREPROCESS(img))
        labels.append(sample[LABEL_FIELD[dataset_name]])
        image_ids.append(f"{dataset_name}_{split}_{idx:06d}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{dataset_name}_{split}.pt"
    torch.save({"tensors": torch.stack(tensors), "labels": labels, "image_ids": image_ids}, cache_path)
    print(f"Saved {len(tensors)} images → {cache_path}")

    # Also save class names for reference
    if hasattr(ds.features[LABEL_FIELD[dataset_name]], "names"):
        names = ds.features[LABEL_FIELD[dataset_name]].names
        names_path = out_dir / f"{dataset_name}_classes.txt"
        names_path.write_text("\n".join(names))
        print(f"Class names → {names_path}")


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

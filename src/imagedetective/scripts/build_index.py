"""build index for image dataset, save to faiss file."""
#

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from imagedetective.embeddings.clip_encoder import CLIPEncoder
from imagedetective.indexing.faiss_index import FaissIndex


def get_all_images(image_folder):
    """get all image paths from folder"""
    image_folder = Path(image_folder)
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    image_paths = []
    
    # walk through all subfolders
    for ext in image_extensions:
        image_paths.extend(image_folder.rglob(f"*{ext}"))
        image_paths.extend(image_folder.rglob(f"*{ext.upper()}"))
    
    return sorted(set(image_paths))


def load_images(image_paths, max_images=None):
    """load images from paths"""
    images = []
    valid_paths = []
    
    for path in image_paths:
        if max_images is not None and len(images) >= max_images: #set a limitation for sometimes too many images
            break
        try:
            img = Image.open(path).convert("RGB")
            images.append(img)
            valid_paths.append(path)
        except Exception as e: # skip problematic images
            print(f"skipping {path}: {e}")
            continue
    
    return images, valid_paths


def build_clip_index(image_folder, output_path, batch_size=32, max_images=None):
    """build faiss index with CLIP global features"""
    
    print("loading CLIP model...")
    clip_encoder = CLIPEncoder()
    
    print("scanning images...")
    image_paths = get_all_images(image_folder)
    print(f"found {len(image_paths)} images")
    
    if max_images is not None:
        image_paths = image_paths[:max_images]
        print(f"using first {max_images} images")
    
    print("loading images into memory...")
    images, valid_paths = load_images(image_paths)
    print(f"loaded {len(images)} images")
    
    print("encoding images with CLIP...")
    all_embeddings = []
    
    for i in tqdm(range(0, len(images), batch_size)):
        batch = images[i:i + batch_size]
        emb = clip_encoder.encode_images(batch)
        all_embeddings.append(emb)
    
    embeddings = torch.cat(all_embeddings, dim=0).numpy()
    print(f"embedding shape: {embeddings.shape}")
    
    # build metadata 
    metadata = [str(p) for p in valid_paths]
    
    print("building FAISS index...")
    index = FaissIndex(dim=clip_encoder.embed_dim, metric="cosine")
    index.add(embeddings, metadata)
    
    print(f"saving index to {output_path}...")
    index.save(output_path)
    print("index created, finished!")
    
    return index


def main():
    parser = argparse.ArgumentParser(description="build CLIP index for image dataset")
    parser.add_argument("--image_folder", type=str, required=True, help="folder containing images")
    parser.add_argument("--output", type=str, default="data/indices/clip_index", help="output path for faiss index")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size for encoding")
    parser.add_argument("--max_images", type=int, default=None, help="max number of images to index")
    
    args = parser.parse_args()
    
    # create output folder if not exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    build_clip_index(
        image_folder=args.image_folder,
        output_path=args.output,
        batch_size=args.batch_size,
        max_images=args.max_images
    )


if __name__ == "__main__":
    main()

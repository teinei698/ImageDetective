"""build index for image dataset, save to faiss file."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from imagedetective.embeddings.clip_encoder import CLIPEncoder
from imagedetective.indexing.faiss_index import FaissIndex

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def tensor_to_pil(chw: np.ndarray) -> Image.Image:
    """Denormalize a CLIP-normalized CHW float32 array to a PIL RGB image."""
    img = chw * _CLIP_STD[:, None, None] + _CLIP_MEAN[:, None, None]
    img = (img * 255).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(img)


# Here to config the output path and the input file path
CONFIG = {
    
    "tensor_file": "data/processed/cifar10_train_tensors.npy",
    "meta_file": "data/processed/cifar10_train_meta.json",
    "output": "data/indices/cifar10_index",
    
    # config the max images to load and the batch size, i choose 500 because 50000 will be huge
    "max_images": 10000,
    "batch_size": 32,
}



def load_tensors(tensor_file, meta_file, max_images=None):
    """
    load tensors from binary file, also need meta json for shape info
    """
    print(f"loading tensors from {tensor_file}...")
    
    # load meta to get shape info
    with open(meta_file, 'r') as f:
        meta = json.load(f)
    
    # ok so meta has n, shape, dtype, labels
    total_images = meta['n']
    shape_info = meta['shape']  # something like [50000, 3, 224, 224]
    dtype_info = meta['dtype']
    labels_data = meta['labels']
    image_ids_data = meta.get('image_ids', [])
    
    print(f"meta says: {total_images} images, shape {shape_info}, dtype {dtype_info}")
    
    # figure out bytes per sample
    # shape is [n, c, h, w], dtype is float32
    samples_to_load = total_images if max_images is None else min(max_images, total_images)
    bytes_per_sample = shape_info[1] * shape_info[2] * shape_info[3] * 4  # 4 bytes for float32

    bytes_to_read = samples_to_load * bytes_per_sample
    print(f"reading {bytes_to_read / 1024 / 1024:.1f} MB...")
    
    images_list = []
    metadata_for_index = []
    
    with open(tensor_file, 'rb') as f:
        for i in tqdm(range(samples_to_load)):
            # read one sample
            raw_bytes = f.read(bytes_per_sample)
            if len(raw_bytes) < bytes_per_sample:
                break  
            

            img_array = np.frombuffer(raw_bytes, dtype=np.float32)
            img_array = img_array.reshape(shape_info[1], shape_info[2], shape_info[3])
            
            pil_image = tensor_to_pil(img_array)
            
            images_list.append(pil_image)
            
            # use the same HF-format image IDs as the patch index so they match at query time
            img_id = image_ids_data[i] if i < len(image_ids_data) else f"idx_{i}"
            metadata_for_index.append(img_id)
    
    print(f"loaded {len(images_list)} images")
    
    return images_list, metadata_for_index


def build_clip_index(output_path=None, batch_size=32, max_images=None, tensor_file=None, meta_file=None):
    """build faiss index with CLIP global features"""
    
    print("loading CLIP model...")
    clip_encoder = CLIPEncoder()
    
    # for keeping track of what we encoded
    metadata_list = []
    embeddings_list = []
    
    # For tensor mode, we need to load the tensors from the binary file and meta json file, and then encode the images with CLIP
    # CASE 1: tensor mode
    if tensor_file is not None:
        print(" |TENSOR MODE |")
        
        images_list, metadata_list = load_tensors(tensor_file, meta_file, max_images)
        
        print("encoding images with CLIP...")
        for i in tqdm(range(0, len(images_list), batch_size)):
            batch = images_list[i:i + batch_size]
            emb = clip_encoder.encode_images(batch)
            embeddings_list.append(emb)
    
    print(f"number of embedding batches: {len(embeddings_list)}")
    
    all_embeddings_tensor = torch.cat(embeddings_list, dim=0)
    embeddings = all_embeddings_tensor.numpy()
    
    print(f"final embedding shape: {embeddings.shape}")
    
    # build FAISS index
    print("building FAISS index...")
    index = FaissIndex(dim=clip_encoder.embed_dim, metric="cosine")
    index.add(embeddings, metadata_list)
    
    print(f"saving index to {output_path}...")
    index.save(output_path)
    print("index created, finished!")
    
    return index


def main():
    parser = argparse.ArgumentParser(description="build CLIP index for image dataset")
    parser.add_argument("--tensor_file", type=str, default=CONFIG["tensor_file"])
    parser.add_argument("--meta_file", type=str, default=CONFIG["meta_file"])
    parser.add_argument("--output", type=str, default=CONFIG["output"])
    parser.add_argument("--max_images", type=int, default=CONFIG["max_images"])
    parser.add_argument("--batch_size", type=int, default=CONFIG["batch_size"])
    
    args = parser.parse_args()
    
    # create output folder if not exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    build_clip_index(
        output_path=args.output,
        batch_size=args.batch_size,
        max_images=args.max_images,
        tensor_file=args.tensor_file,
        meta_file=args.meta_file
    )


if __name__ == "__main__":
    main()

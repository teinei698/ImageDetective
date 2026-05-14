#!/usr/bin/env python3
"""Test script for SAM1Segmenter using Meta's Segment Anything Model."""

import sys
sys.path.insert(0, "src")

from imagedetective.segmentation.sam_segmenter import SAM1Segmenter

try:
    from PIL import Image
    import numpy as np
    import urllib.request
except ImportError:
    print("Install Pillow: pip install Pillow")
    exit(1)


def main():
    print("Initializing SAM1Segmenter...")
    segmenter = SAM1Segmenter(
        model_path="sam_vit_b_01ec64.pth",
        points_per_side=32,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
    )

    if segmenter.mask_generator is None:
        print("ERROR: SAM model not loaded!")
        return 1

    print("Downloading test image...")
    image_url = "https://huggingface.co/datasets/hf-internal-testing/sam2-fixtures/resolve/main/truck.jpg"
    urllib.request.urlretrieve(image_url, "/tmp/test_sam.jpg")
    image = Image.open("/tmp/test_sam.jpg")
    print(f"Image size: {image.size}")

    print("Segmenting image...")
    segments = segmenter.segment_image(image, num_segments=5)

    print(f"\nFound {len(segments)} segments")
    for i, (mask, cropped) in enumerate(segments):
        h, w = mask.shape[:2]
        assert len(mask.shape) == 2, f"Mask should be 2D, got {mask.shape}"
        cropped_array = np.array(cropped)
        has_alpha = cropped_array.shape[2] == 4 if len(cropped_array.shape) == 3 else False
        print(f"  Segment {i+1}: mask={mask.shape}, cropped={cropped.size}, has_alpha={has_alpha}")

        mask_viz = Image.fromarray(mask).convert("L")
        mask_viz.save(f"/tmp/sam_segment_{i+1}_mask.png")
        cropped.save(f"/tmp/sam_segment_{i+1}_cropped.png")

    print("\nSaved visualizations to /tmp/sam_segment_*.png")
    print("\nSUCCESS: SAM1Segmenter is working correctly!")
    return 0


if __name__ == "__main__":
    exit(main())

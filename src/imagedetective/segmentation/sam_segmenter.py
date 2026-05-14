"""
SAM1 Segmenter - single image segmentation with Meta's Segment Anything Model.

Usage:
    from imagedetective.segmentation import SAM1Segmenter

    segmenter = SAM1Segmenter()
    segments = segmenter.segment_image(image)

Requirements:
    pip install segment-anything Pillow as the prerequisite, but i ll upload the downloaded model because it is not too big
    Model: sam_vit_b_01ec64.pth
"""

import os
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image


class SAM1Segmenter:


    def __init__(
        self,
        model_path: str = "sam_vit_b_01ec64.pth",
        model_type: str = "vit_b",
        device: str = None,
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
        min_mask_region_area: int = 100,
    ):

        if device is None:
            device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu" # I only have CPU in Mac, it will be much easier if you have GPU
        self.device = device
        self.model = None
        self.mask_generator = None

        # If there has no model in your end
        try:
            from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"SAM model not found at {model_path}.\n"
                    f"Please download use the instruction in this code documentation"
                    f"  - vit_b: sam_vit_b_01ec64.pth\n"
                    f"  - vit_l: sam_vit_l_0b3195.pth\n"
                    f"  - vit_h: sam_vit_h_4b8939.pth"
                )

            sam = sam_model_registry[model_type](checkpoint=model_path)
            sam.to(device=self.device)
            sam.eval()

            self.model = sam
            self.mask_generator = SamAutomaticMaskGenerator(
                model=sam,
                points_per_side=points_per_side,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                min_mask_region_area=min_mask_region_area,
                crop_n_layers=0,
                crop_n_points_downscale_factor=1,
            )
            print(f"SAM1 loaded on {self.device} using {model_type}")

        except ImportError:
            print("segment_anything not installed. Run: pip install segment-anything")
            print("Please download use the instruction in this code documentation")
        except Exception as e:
            print(f"Failed to load SAM model: {e}")
            self.model = None
            self.mask_generator = None

    def segment_image(
        self,
        image: Image.Image,
        num_segments: int = None,
        max_area_ratio: float = 0.9,
    ) -> List[Tuple[np.ndarray, Image.Image]]:

        if self.mask_generator is None:
            raise RuntimeError("SAM model failed to load. Segmentation unavailable.")

        img_array = np.array(image)
        height, width = img_array.shape[:2]
        max_pixels = max_area_ratio * width * height

        masks = self.mask_generator.generate(img_array)

        result = []
        for mask_data in masks:
            segmentation = mask_data["segmentation"]
            area = mask_data["area"]

            if area < 100 or area > max_pixels:
                continue

            mask_uint8 = segmentation.astype(np.uint8) * 255
            cropped = self._crop_with_mask(image, mask_uint8)
            result.append((mask_uint8, cropped))

            if num_segments and len(result) >= num_segments:
                break

        if not result:
            raise RuntimeError("SAM produced no valid segments.")

        return result

    def _crop_with_mask(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        """Crop image using binary mask, returns cropped image with transparency."""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)

        if not rows.any() or not cols.any():
            return image

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        cropped = image.crop((cmin, rmin, cmax + 1, rmax + 1))
        cropped_array = np.array(cropped)
        mask_cropped = mask[rmin:rmax + 1, cmin:cmax + 1]

        if len(cropped_array.shape) == 3 and cropped_array.shape[2] == 3:
            alpha = np.zeros((cropped_array.shape[0], cropped_array.shape[1]), dtype=np.uint8)
            if len(mask_cropped.shape) == 3:
                mask_cropped = mask_cropped[:, :, 0]
            alpha[mask_cropped > 0] = 255
            cropped_array = np.dstack([cropped_array, alpha])

        return Image.fromarray(cropped_array)


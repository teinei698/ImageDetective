"""
SAM1 and SAM2 segmenters — same interface, drop-in replaceable.

SAM1: CPU only (MPS lacks float64 support needed by SAM1 internals)
SAM2: MPS / CUDA / CPU — use this on Apple Silicon

Models go in models/:
  SAM1 vit_b  — models/sam_vit_b_01ec64.pth
              — https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
  SAM2 small  — models/sam2.1_hiera_small.pt
              — https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
"""

import os
import numpy as np
from PIL import Image


def _best_device(mps_ok: bool = True) -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if mps_ok and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _crop_with_mask(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return image
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = image.crop((cmin, rmin, cmax + 1, rmax + 1))
    arr = np.array(cropped)
    mask_crop = mask[rmin:rmax + 1, cmin:cmax + 1]
    if arr.ndim == 3 and arr.shape[2] == 3:
        if mask_crop.ndim == 3:
            mask_crop = mask_crop[:, :, 0]
        alpha = np.zeros(arr.shape[:2], dtype=np.uint8)
        alpha[mask_crop > 0] = 255
        arr = np.dstack([arr, alpha])
    return Image.fromarray(arr)


def _masks_to_segments(
    masks: list,
    image: Image.Image,
    max_area_ratio: float,
    num_segments: int | None,
) -> list[tuple[np.ndarray, Image.Image]]:
    h, w = np.array(image).shape[:2]
    max_pixels = max_area_ratio * w * h
    result = []
    for m in masks:
        seg = m["segmentation"]
        area = m["area"]
        if area < 100 or area > max_pixels:
            continue
        mask_u8 = seg.astype(np.uint8) * 255
        result.append((mask_u8, _crop_with_mask(image, mask_u8)))
        if num_segments and len(result) >= num_segments:
            break
    return result


class SAM1Segmenter:
    """SAM1 — CPU only (MPS incompatible due to float64 ops)."""

    def __init__(
        self,
        model_path: str = "models/sam_vit_b_01ec64.pth",
        model_type: str = "vit_b",
        device: str | None = None,
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
        min_mask_region_area: int = 100,
    ):
        # MPS not supported: SAM1 internally creates float64 tensors
        self.device = device or _best_device(mps_ok=False)
        self.mask_generator = None

        try:
            from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"SAM1 checkpoint not found: {model_path}")

            sam = sam_model_registry[model_type](checkpoint=model_path)
            sam.to(device=self.device).eval()
            self.mask_generator = SamAutomaticMaskGenerator(
                model=sam,
                points_per_side=points_per_side,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                min_mask_region_area=min_mask_region_area,
                crop_n_layers=0,
                crop_n_points_downscale_factor=1,
            )
            print(f"SAM1 loaded on {self.device} ({model_type})")
        except ImportError as e:
            print(f"SAM1 import failed: {e}. Run: uv sync")
        except Exception as e:
            print(f"SAM1 load failed: {e}")

    def segment_image(
        self,
        image: Image.Image,
        num_segments: int | None = None,
        max_area_ratio: float = 0.9,
    ) -> list[tuple[np.ndarray, Image.Image]]:
        if self.mask_generator is None:
            raise RuntimeError("SAM1 not loaded.")
        masks = self.mask_generator.generate(np.array(image))
        result = _masks_to_segments(masks, image, max_area_ratio, num_segments)
        if not result:
            raise RuntimeError("SAM1 produced no valid segments.")
        return result


class SAM2Segmenter:
    """SAM2 — supports MPS / CUDA / CPU. Preferred on Apple Silicon."""

    def __init__(
        self,
        model_path: str = "models/sam2.1_hiera_small.pt",
        config: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
        device: str | None = None,
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
        min_mask_region_area: int = 100,
    ):
        self.device = device or _best_device(mps_ok=True)
        self.mask_generator = None

        try:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"SAM2 checkpoint not found: {model_path}")

            sam2 = build_sam2(config, model_path, device=self.device)
            self.mask_generator = SAM2AutomaticMaskGenerator(
                sam2,
                points_per_side=points_per_side,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                min_mask_region_area=min_mask_region_area,
            )
            print(f"SAM2 loaded on {self.device} ({os.path.basename(model_path)})")
        except ImportError as e:
            print(f"SAM2 import failed: {e}. Run: uv sync")
        except Exception as e:
            print(f"SAM2 load failed: {e}")

    def segment_image(
        self,
        image: Image.Image,
        num_segments: int | None = None,
        max_area_ratio: float = 0.9,
    ) -> list[tuple[np.ndarray, Image.Image]]:
        if self.mask_generator is None:
            raise RuntimeError("SAM2 not loaded.")
        masks = self.mask_generator.generate(np.array(image))
        result = _masks_to_segments(masks, image, max_area_ratio, num_segments)
        if not result:
            raise RuntimeError("SAM2 produced no valid segments.")
        return result

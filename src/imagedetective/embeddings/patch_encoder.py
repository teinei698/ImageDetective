"""Patch-level ViT encoder — extracts per-spatial-patch embeddings for fine-grained matching."""

import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


_DEFAULT_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class PatchEncoder:
    def __init__(self, model_name: str = "vit_base_patch16_224", device: str | None = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        # forward_features returns (B, N_patches+1, D); we drop the CLS token
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.model.eval().to(self.device)
        self.transform = _DEFAULT_TRANSFORM

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Returns (B, N_patches, D) normalized patch embeddings."""
        batch = torch.stack([self.transform(img) for img in images]).to(self.device)
        tokens = self.model.forward_features(batch)  # (B, N+1, D)
        patches = tokens[:, 1:, :]                   # drop CLS token
        return F.normalize(patches, dim=-1).cpu()

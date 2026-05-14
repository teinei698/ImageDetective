# DINOv2 Patch Encoder

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import timm
from torchvision import transforms


# image transform, same as typical ViT
_TRANSFORM = transforms.Compose([
    transforms.Resize((518, 518)),  # dinov2 uses 518x518 as a default
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# timm model name mapping
_TIMM_MODEL_NAMES = {
    "small": "vit_small_patch14_dinov2.lvd142m",
    "base": "vit_base_patch14_dinov2.lvd142m",
    "large": "vit_large_patch14_dinov2.lvd142m",
}


class Dinov2Encoder:
    def __init__(self, model_size: str = "large", device: str | None = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.model_size = model_size

        model_name = _TIMM_MODEL_NAMES.get(model_size, _TIMM_MODEL_NAMES["large"])
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0)

        self.model.eval().to(self.device)
        self.transform = _TRANSFORM

        self.feature_dim = self.model.embed_dim

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        # convert images to tensor and run through model
        batch = torch.stack([self.transform(img) for img in images]).to(self.device)
        
        # get features
        if hasattr(self.model, 'forward_features'):
            features = self.model.forward_features(batch)
        else:
            features = self.model(batch)
        
        # remove CLS token, keep only patch tokens
        # assuming features shape is (B, N+1, D) where 1 is CLS
        if features.shape[1] > 1:
            patches = features[:, 1:, :]
        else:
            patches = features
        
        # normalize
        result = F.normalize(patches, dim=-1)

        return result.cpu()


if __name__ == "__main__":
    # quick test when running the file directly, so it doesn't influence when import
    test_image = Image.fromarray(
        np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)
    )
    encoder = Dinov2Encoder(model_size="small")
    output = encoder.encode_images([test_image])
    print(f"Output shape: {output.shape}")

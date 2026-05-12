"""Global CLIP encoder — maps images and text to a shared embedding space."""

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image


class CLIPEncoder:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: str | None = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval().to(self.device)

    @property
    def embed_dim(self) -> int:
        return self.model.visual.output_dim

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        feats = self.model.encode_image(batch)
        return F.normalize(feats, dim=-1).cpu()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        return F.normalize(feats, dim=-1).cpu()

    def similarity(self, image_embs: torch.Tensor, text_embs: torch.Tensor) -> torch.Tensor:
        """Cosine similarity matrix: (N_images, N_texts)."""
        return image_embs @ text_embs.T

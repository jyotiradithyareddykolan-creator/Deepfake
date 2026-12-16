"""Frozen pretrained image backbones that turn aligned 224x224 face crops into embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import cast

import numpy as np
import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ImageBackbone(ABC, nn.Module):
    name: str
    dim: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def preprocess(self, crops: list[np.ndarray] | np.ndarray) -> torch.Tensor:
        """uint8 RGB HxWx3 crops (already 224x224) -> normalised NCHW float tensor."""
        arr = np.stack(list(crops)).astype(np.float32) / 255.0
        x = torch.from_numpy(arr).permute(0, 3, 1, 2)
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        return (x - mean) / std

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised NCHW -> (N, dim) embedding. Must be differentiable w.r.t. x."""

    @torch.inference_mode()
    def embed(self, crops: list[np.ndarray] | np.ndarray, batch_size: int = 32) -> np.ndarray:
        out = []
        crops = list(crops)
        for i in range(0, len(crops), batch_size):
            out.append(self.forward(self.preprocess(crops[i:i + batch_size])).float().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)


class EfficientNetBackbone(ImageBackbone):
    """timm EfficientNet-B0 (ImageNet). Global-average-pooled 1280-d features; Grad-CAM capable."""

    def __init__(self, model_name: str = "efficientnet_b0.ra_in1k") -> None:
        super().__init__()
        import timm

        self.name = f"timm/{model_name}"
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0).eval()
        self.dim = int(cast(int, self.model.num_features))
        self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def cam_layer(self) -> nn.Module:
        return cast(nn.Module, self.model.bn2)  # last conv block output (7x7 for 224 input)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ClipBackbone(ImageBackbone):
    """OpenAI CLIP ViT-B/16 vision tower (frozen). Pooled 768-d CLS embedding."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch16") -> None:
        super().__init__()
        from transformers import CLIPVisionModel

        self.name = model_name
        self.model = CLIPVisionModel.from_pretrained(model_name).eval()
        self.dim = int(self.model.config.hidden_size)
        self.mean, self.std = CLIP_MEAN, CLIP_STD
        for p in self.model.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).pooler_output


BACKBONES: dict[str, type[ImageBackbone]] = {"effnet_b0": EfficientNetBackbone, "clip_vit_b16": ClipBackbone}


def build_backbone(key: str) -> ImageBackbone:
    if key not in BACKBONES:
        raise KeyError(f"unknown image backbone '{key}', choose from {sorted(BACKBONES)}")
    return BACKBONES[key]()

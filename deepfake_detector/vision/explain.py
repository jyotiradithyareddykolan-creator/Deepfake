"""Explainability for the face classifier.

* Grad-CAM (Selvaraju et al., 2017) for CNN backbones: gradient of the *fake logit* w.r.t. the last conv
  feature map, channel-weighted and ReLU'd. It shows which regions of the crop most increased the fake
  score. It is a saliency approximation, not a causal explanation.
* Occlusion sensitivity for any backbone: drop in the fake logit when a grey patch hides each region.
  Slower, model-agnostic and directly tied to the model output.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from deepfake_detector.heads import LinearHead
from deepfake_detector.vision.backbones import ImageBackbone


def grad_cam(backbone: ImageBackbone, head: LinearHead, crop: np.ndarray) -> np.ndarray:
    layer = getattr(backbone, "cam_layer", None)
    if layer is None:
        raise ValueError("backbone has no convolutional CAM layer")
    store: dict[str, torch.Tensor] = {}

    def fwd_hook(_m: torch.nn.Module, _i: tuple, out: torch.Tensor) -> None:
        out.retain_grad()
        store["act"] = out

    handle = layer.register_forward_hook(fwd_hook)
    try:
        x = backbone.preprocess([crop])
        with torch.enable_grad():
            x.requires_grad_(True)  # frozen weights: give autograd a leaf so the graph is built
            logit = head(backbone(x))[0]
            logit.backward()
        act = store["act"]
        grad = act.grad
        assert grad is not None
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1))[0].detach().numpy()
    finally:
        handle.remove()
    cam = cv2.resize(cam, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
    return _normalise(cam)


def occlusion(backbone: ImageBackbone, head: LinearHead, crop: np.ndarray, grid: int = 7) -> np.ndarray:
    h, w = crop.shape[:2]
    ph, pw = h // grid, w // grid
    variants = [crop]
    for i in range(grid):
        for j in range(grid):
            v = crop.copy()
            v[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw] = 128
            variants.append(v)
    with torch.inference_mode():
        logits = head(torch.as_tensor(backbone.embed(variants))).numpy()
    drop = np.maximum(logits[0] - logits[1:], 0).reshape(grid, grid).astype(np.float32)
    return _normalise(cv2.resize(drop, (w, h), interpolation=cv2.INTER_CUBIC))


def _normalise(m: np.ndarray) -> np.ndarray:
    m = m - m.min()
    peak = m.max()
    return (m / peak).astype(np.float32) if peak > 1e-8 else np.zeros_like(m, dtype=np.float32)


def overlay(crop: np.ndarray, saliency: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((saliency * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (crop.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha).astype(np.uint8)

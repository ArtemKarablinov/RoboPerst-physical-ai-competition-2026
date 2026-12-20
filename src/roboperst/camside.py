"""Camera-side classifier, shared by training (fork-2) and the router adapter (fork-1): which exterior frame is the LEFT
shoulder camera.

The board feeds image.exterior / image.exterior_2 in a random order per episode. Locally image.exterior is the right
shoulder camera and image.exterior_2 the left one. On the left camera the robot base and its status light sit at the
bottom right.

One module, so that training frames and the router's raw frames go through the same resize:
- `preprocess(raw)`: raw RGB uint8 (H, W, 3) at any size -> float tensor (1, 3, 90, 160), by area interpolation and
  fixed normalisation.
- `CamSide`: a small CNN h made mirror-antisymmetric, g(x) = h(x) - h(flip_lr(x)), so g(flip x) = -g(x). g > 0 means
  "left shoulder camera".
- `score_pair(model, exterior, exterior_2)`: margin = g(exterior) - g(exterior_2); margin > 0 means the left camera is
  in image.exterior. The caller keeps its default mapping when |margin| is below its threshold.

Torch only (no PIL or cv2), CPU or CUDA. Weights are a float32 state_dict saved with torch.save.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 90, 160
MEAN, STD = 0.45, 0.25


def preprocess(raw, device=None) -> torch.Tensor:
    """raw: RGB uint8 array or tensor (H, W, 3), or a batch (B, H, W, 3), at any resolution -> (B, 3, 90, 160) float."""
    x = torch.as_tensor(np.ascontiguousarray(raw) if isinstance(raw, np.ndarray) else raw)
    if x.ndim == 3:
        x = x[None]
    assert x.ndim == 4 and x.shape[-1] == 3 and x.dtype == torch.uint8, (x.shape, x.dtype)
    x = x.to(device or 'cpu').permute(0, 3, 1, 2).float()
    if x.shape[-2:] != (H, W):
        x = F.interpolate(x, size=(H, W), mode='area')
    return (x / 255.0 - MEAN) / STD


def to_uint8_small(raw) -> np.ndarray:
    """The preprocessed frame back as uint8 (B, 90, 160, 3): what training stores on disk (lossless round trip of
    the resize up to rounding; `normalize_small` then repeats the normalisation)."""
    x = preprocess(raw) * STD + MEAN
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def normalize_small(small) -> torch.Tensor:
    """uint8 (B, 90, 160, 3) from `to_uint8_small` -> normalised (B, 3, 90, 160)."""
    x = torch.as_tensor(np.ascontiguousarray(small)).permute(0, 3, 1, 2).float()
    return (x / 255.0 - MEAN) / STD


class _H(nn.Module):
    def __init__(self, c: int = 16):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.f = nn.Sequential(blk(3, c), blk(c, 2 * c), blk(2 * c, 2 * c), blk(2 * c, 4 * c))  # 90x160 -> 6x10
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * c * 6 * 10, 1))

    def forward(self, x):
        return self.head(self.f(x).flatten(1)).squeeze(1)


class CamSide(nn.Module):
    """g(x) = h(x) - h(flip_lr(x)); > 0 means left shoulder camera."""

    def __init__(self, c: int = 16):
        super().__init__()
        self.h = _H(c)

    def forward(self, x):
        return self.h(x) - self.h(torch.flip(x, dims=[3]))


def load(path, device='cpu') -> CamSide:
    m = CamSide()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


@torch.no_grad()
def score_pair(model: CamSide, exterior, exterior_2) -> tuple[bool, float]:
    """Raw RGB uint8 frames of image.exterior and image.exterior_2 -> (left camera in image.exterior, margin)."""
    dev = next(model.parameters()).device
    g = model(torch.cat([preprocess(exterior, dev), preprocess(exterior_2, dev)])).float().cpu()
    margin = float(g[0] - g[1])
    return margin > 0, margin

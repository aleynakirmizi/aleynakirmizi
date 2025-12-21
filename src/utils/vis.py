from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image


def colorize_mask(mask: np.ndarray, palette: Sequence[tuple[int, int, int]], ignore_index: int = 255) -> Image.Image:
    """
    mask: (H,W) int array with values 0..C-1, and possibly ignore_index.
    Returns: RGB PIL image.
    """
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in enumerate(palette):
        out[mask == cls_id] = np.array(color, dtype=np.uint8)
    if ignore_index is not None:
        out[mask == ignore_index] = np.array((0, 0, 0), dtype=np.uint8)
    return Image.fromarray(out, mode="RGB")


def overlay(image_rgb: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    image_rgb, mask_rgb: (H,W,3) uint8
    """
    image_f = image_rgb.astype(np.float32)
    mask_f = mask_rgb.astype(np.float32)
    out = (1 - alpha) * image_f + alpha * mask_f
    return np.clip(out, 0, 255).astype(np.uint8)


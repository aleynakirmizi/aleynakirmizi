from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from .utils_cityscapes import encode_label_ids_to_train_ids


def _pil_to_chw_float01(img: Image.Image) -> torch.Tensor:
    arr = np.array(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape={arr.shape}")
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def _pil_mask_to_train_ids(mask: Image.Image) -> torch.Tensor:
    label_ids = np.array(mask, dtype=np.uint8)
    train_ids = encode_label_ids_to_train_ids(label_ids)
    return torch.from_numpy(train_ids.astype(np.int64))


def _resize_pair(img: Image.Image, mask: Optional[Image.Image], size_hw: Tuple[int, int]) -> Tuple[Image.Image, Optional[Image.Image]]:
    h, w = size_hw
    img_r = img.resize((w, h), resample=Image.BILINEAR)
    if mask is None:
        return img_r, None
    mask_r = mask.resize((w, h), resample=Image.NEAREST)
    return img_r, mask_r


def _pad_if_needed(img: Image.Image, mask: Optional[Image.Image], min_hw: Tuple[int, int], fill_img=(0, 0, 0), fill_mask=0) -> Tuple[Image.Image, Optional[Image.Image]]:
    min_h, min_w = min_hw
    w, h = img.size
    pad_w = max(0, min_w - w)
    pad_h = max(0, min_h - h)
    if pad_w == 0 and pad_h == 0:
        return img, mask

    new_w, new_h = w + pad_w, h + pad_h
    img_canvas = Image.new("RGB", (new_w, new_h), fill_img)
    img_canvas.paste(img, (0, 0))
    if mask is None:
        return img_canvas, None
    mask_canvas = Image.new("L", (new_w, new_h), fill_mask)
    mask_canvas.paste(mask, (0, 0))
    return img_canvas, mask_canvas


def _random_crop_pair(img: Image.Image, mask: Optional[Image.Image], crop_hw: Tuple[int, int]) -> Tuple[Image.Image, Optional[Image.Image]]:
    crop_h, crop_w = crop_hw
    w, h = img.size
    if w == crop_w and h == crop_h:
        return img, mask
    if w < crop_w or h < crop_h:
        raise ValueError("Call pad before random crop if needed.")
    x0 = random.randint(0, w - crop_w)
    y0 = random.randint(0, h - crop_h)
    img_c = img.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    if mask is None:
        return img_c, None
    mask_c = mask.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    return img_c, mask_c


def _hflip_pair(img: Image.Image, mask: Optional[Image.Image]) -> Tuple[Image.Image, Optional[Image.Image]]:
    img_f = img.transpose(Image.FLIP_LEFT_RIGHT)
    if mask is None:
        return img_f, None
    mask_f = mask.transpose(Image.FLIP_LEFT_RIGHT)
    return img_f, mask_f


@dataclass(frozen=True)
class SegTrainTransform:
    crop_hw: Tuple[int, int] = (512, 1024)
    scale_range: Tuple[float, float] = (0.5, 2.0)
    hflip_prob: float = 0.5
    color_jitter: float = 0.2  # simple brightness/contrast/saturation factor
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __call__(self, img: Image.Image, mask: Optional[Image.Image]):
        # Random scale
        s = random.uniform(*self.scale_range)
        w, h = img.size
        new_w = max(1, int(round(w * s)))
        new_h = max(1, int(round(h * s)))
        img, mask = _resize_pair(img, mask, (new_h, new_w))

        # Random horizontal flip
        if random.random() < self.hflip_prob:
            img, mask = _hflip_pair(img, mask)

        # Simple color jitter (brightness/contrast/saturation) without torchvision dependency.
        if self.color_jitter > 0:
            # brightness
            b = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
            img = Image.fromarray(np.clip(np.array(img, dtype=np.float32) * b, 0, 255).astype(np.uint8))
            # contrast
            c = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
            arr = np.array(img, dtype=np.float32)
            mean = arr.mean(axis=(0, 1), keepdims=True)
            img = Image.fromarray(np.clip((arr - mean) * c + mean, 0, 255).astype(np.uint8))
            # saturation (approx via lerp to gray)
            s_fac = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
            arr = np.array(img, dtype=np.float32)
            gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]
            arr = np.clip(gray + (arr - gray) * s_fac, 0, 255)
            img = Image.fromarray(arr.astype(np.uint8))

        # Pad then random crop
        img, mask = _pad_if_needed(img, mask, self.crop_hw, fill_img=(0, 0, 0), fill_mask=0)
        img, mask = _random_crop_pair(img, mask, self.crop_hw)

        img_t = _pil_to_chw_float01(img)
        img_t = (img_t - torch.tensor(self.mean)[:, None, None]) / torch.tensor(self.std)[:, None, None]
        mask_t = None if mask is None else _pil_mask_to_train_ids(mask)
        return img_t, mask_t


@dataclass(frozen=True)
class SegValTransform:
    resize_hw: Optional[Tuple[int, int]] = None  # e.g. (512,1024) or None for native
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __call__(self, img: Image.Image, mask: Optional[Image.Image]):
        if self.resize_hw is not None:
            img, mask = _resize_pair(img, mask, self.resize_hw)
        img_t = _pil_to_chw_float01(img)
        img_t = (img_t - torch.tensor(self.mean)[:, None, None]) / torch.tensor(self.std)[:, None, None]
        mask_t = None if mask is None else _pil_mask_to_train_ids(mask)
        return img_t, mask_t


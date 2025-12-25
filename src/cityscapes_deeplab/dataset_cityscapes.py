from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .utils_cityscapes import encode_label_ids_to_train_ids


@dataclass(frozen=True)
class CityscapesPaths:
    """
    Expected Cityscapes folder layout:
      <root>/
        leftImg8bit/{train,val,test}/<city>/*_leftImg8bit.png
        gtFine/{train,val,test}/<city>/*_gtFine_labelIds.png
    """

    root: Path
    split: str  # train|val|test
    left_dir: Path
    gt_dir: Path


def _default_cityscapes_paths(root: str | os.PathLike, split: str) -> CityscapesPaths:
    root = Path(root)
    return CityscapesPaths(
        root=root,
        split=split,
        left_dir=root / "leftImg8bit" / split,
        gt_dir=root / "gtFine" / split,
    )


def _collect_pairs(left_dir: Path, gt_dir: Path, split: str) -> List[Tuple[Path, Optional[Path]]]:
    if not left_dir.exists():
        raise FileNotFoundError(f"Missing leftImg8bit split dir: {left_dir}")
    if split != "test" and not gt_dir.exists():
        raise FileNotFoundError(f"Missing gtFine split dir: {gt_dir}")

    pairs: List[Tuple[Path, Optional[Path]]] = []
    for city_dir in sorted([p for p in left_dir.iterdir() if p.is_dir()]):
        for img_path in sorted(city_dir.glob("*_leftImg8bit.png")):
            if split == "test":
                pairs.append((img_path, None))
                continue
            rel_city = city_dir.name
            stem = img_path.name.replace("_leftImg8bit.png", "")
            gt_path = gt_dir / rel_city / f"{stem}_gtFine_labelIds.png"
            if not gt_path.exists():
                raise FileNotFoundError(f"Missing GT mask for {img_path}: expected {gt_path}")
            pairs.append((img_path, gt_path))

    if not pairs:
        raise RuntimeError(f"No images found under {left_dir} (did you unzip the dataset?)")
    return pairs


class CityscapesSegmentation(Dataset):
    def __init__(
        self,
        root: str | os.PathLike,
        split: str,
        transforms: Optional[Callable[[Image.Image, Optional[Image.Image]], Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
        return_paths: bool = False,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of: train, val, test")

        paths = _default_cityscapes_paths(root, split)
        self.root = paths.root
        self.split = split
        self.left_dir = paths.left_dir
        self.gt_dir = paths.gt_dir
        self.pairs = _collect_pairs(self.left_dir, self.gt_dir, split)
        self.transforms = transforms
        self.return_paths = return_paths

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, gt_path = self.pairs[idx]
        img = Image.open(img_path).convert("RGB")
        mask_img: Optional[Image.Image] = None
        if gt_path is not None:
            mask_img = Image.open(gt_path)  # labelIds (single channel)

        if self.transforms is not None:
            img_t, mask_t = self.transforms(img, mask_img)
        else:
            # Minimal default: tensor conversion without resize/crop.
            img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
            mask_t = None
            if mask_img is not None:
                label_ids = np.array(mask_img, dtype=np.uint8)
                train_ids = encode_label_ids_to_train_ids(label_ids)
                mask_t = torch.from_numpy(train_ids.astype(np.int64))

        if self.return_paths:
            return img_t, mask_t, str(img_path), (str(gt_path) if gt_path is not None else None)
        return img_t, mask_t


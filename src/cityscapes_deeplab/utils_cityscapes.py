from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class CityscapesClass:
    name: str
    train_id: int
    color: Tuple[int, int, int]


# Cityscapes 19-class training set (trainId) + official colors.
CITYSCAPES_19: List[CityscapesClass] = [
    CityscapesClass("road", 0, (128, 64, 128)),
    CityscapesClass("sidewalk", 1, (244, 35, 232)),
    CityscapesClass("building", 2, (70, 70, 70)),
    CityscapesClass("wall", 3, (102, 102, 156)),
    CityscapesClass("fence", 4, (190, 153, 153)),
    CityscapesClass("pole", 5, (153, 153, 153)),
    CityscapesClass("traffic light", 6, (250, 170, 30)),
    CityscapesClass("traffic sign", 7, (220, 220, 0)),
    CityscapesClass("vegetation", 8, (107, 142, 35)),
    CityscapesClass("terrain", 9, (152, 251, 152)),
    CityscapesClass("sky", 10, (70, 130, 180)),
    CityscapesClass("person", 11, (220, 20, 60)),
    CityscapesClass("rider", 12, (255, 0, 0)),
    CityscapesClass("car", 13, (0, 0, 142)),
    CityscapesClass("truck", 14, (0, 0, 70)),
    CityscapesClass("bus", 15, (0, 60, 100)),
    CityscapesClass("train", 16, (0, 80, 100)),
    CityscapesClass("motorcycle", 17, (0, 0, 230)),
    CityscapesClass("bicycle", 18, (119, 11, 32)),
]


def label_id_to_train_id_map() -> Dict[int, int]:
    """
    Map Cityscapes 'labelIds' (0..33) -> 'trainIds' (0..18) with 255 as ignore.
    This matches the official Cityscapes mapping.
    """
    # fmt: off
    mapping = {
        0: 255,  # unlabeled
        1: 255,  # ego vehicle
        2: 255,  # rectification border
        3: 255,  # out of roi
        4: 255,  # static
        5: 255,  # dynamic
        6: 255,  # ground
        7: 0,    # road
        8: 1,    # sidewalk
        9: 255,  # parking
        10: 255, # rail track
        11: 2,   # building
        12: 3,   # wall
        13: 4,   # fence
        14: 255, # guard rail
        15: 255, # bridge
        16: 255, # tunnel
        17: 5,   # pole
        18: 255, # polegroup
        19: 6,   # traffic light
        20: 7,   # traffic sign
        21: 8,   # vegetation
        22: 9,   # terrain
        23: 10,  # sky
        24: 11,  # person
        25: 12,  # rider
        26: 13,  # car
        27: 14,  # truck
        28: 15,  # bus
        29: 255, # caravan
        30: 255, # trailer
        31: 16,  # train
        32: 17,  # motorcycle
        33: 18,  # bicycle
        -1: 255, # license plate / unknown
    }
    # fmt: on
    return mapping


def encode_label_ids_to_train_ids(label_id_mask: np.ndarray) -> np.ndarray:
    """
    Convert a 2D labelIds mask (H,W) to trainIds mask (H,W) with ignore=255.
    """
    if label_id_mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H,W), got shape={label_id_mask.shape}")

    mapping = label_id_to_train_id_map()
    # Build LUT up to 33, plus 255 fallback. labelIds are typically uint8 in PNG.
    lut = np.full((256,), 255, dtype=np.uint8)
    for k, v in mapping.items():
        if 0 <= k < 256:
            lut[k] = np.uint8(v)
    return lut[label_id_mask.astype(np.uint8)]


def decode_train_ids_to_color(train_id_mask: np.ndarray, ignore_color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """
    Convert a trainIds mask (H,W) with ignore=255 to an RGB image (H,W,3).
    """
    if train_id_mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H,W), got shape={train_id_mask.shape}")

    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[:, :] = np.array(ignore_color, dtype=np.uint8)
    for c in CITYSCAPES_19:
        palette[c.train_id] = np.array(c.color, dtype=np.uint8)

    return palette[train_id_mask.astype(np.uint8)]


from __future__ import annotations

import numpy as np
import torch


def _fast_hist(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    """
    pred, target: int arrays (H,W) with values in [0..num_classes-1], target may include ignore=255 already filtered out.
    """
    k = (target >= 0) & (target < num_classes)
    return np.bincount(
        num_classes * target[k].astype(np.int64) + pred[k].astype(np.int64),
        minlength=num_classes**2,
    ).reshape(num_classes, num_classes)


@torch.no_grad()
def confusion_matrix_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> np.ndarray:
    """
    logits: (N,C,H,W)
    target: (N,H,W) long
    """
    pred = torch.argmax(logits, dim=1)  # (N,H,W)
    pred_np = pred.detach().cpu().numpy().astype(np.int64)
    target_np = target.detach().cpu().numpy().astype(np.int64)

    hist = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(pred_np, target_np, strict=True):
        m = t != ignore_index
        hist += _fast_hist(p[m], t[m], num_classes=num_classes)
    return hist


def compute_iou_from_confusion(hist: np.ndarray) -> tuple[float, np.ndarray]:
    """
    hist: (C,C) confusion matrix where rows are gt and columns are pred.
    Returns: (mIoU, per_class_iou)
    """
    diag = np.diag(hist).astype(np.float64)
    denom = hist.sum(1) + hist.sum(0) - diag
    iou = np.divide(diag, denom, out=np.zeros_like(diag), where=denom > 0)
    miou = float(np.nanmean(iou)) if iou.size else 0.0
    return miou, iou


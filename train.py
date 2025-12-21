from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.cityscapes_dataset import CityscapesFineSegmentation, SegTransform
from src.models.unet import UNet
from src.utils.metrics import compute_iou_from_confusion, confusion_matrix_from_logits


@dataclass
class TrainConfig:
    data_root: str
    out_dir: str = "outputs/cityscapes_unet"
    epochs: int = 50
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-2
    num_workers: int = 4
    img_h: int = 512
    img_w: int = 1024
    base_channels: int = 64
    num_classes: int = 19
    ignore_index: int = 255
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    log_every: int = 50


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_miou: float, cfg: TrainConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_miou": best_miou,
            "cfg": asdict(cfg),
        },
        path,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    log_every: int,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    hist = np.zeros((num_classes, num_classes), dtype=np.int64)

    pbar = tqdm(loader, desc="train", leave=False)
    for step, (x, y) in enumerate(pbar, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        running_loss += float(loss.detach().cpu().item())
        hist += confusion_matrix_from_logits(logits, y, num_classes=num_classes, ignore_index=ignore_index)

        if log_every > 0 and step % log_every == 0:
            miou, _ = compute_iou_from_confusion(hist)
            pbar.set_postfix(loss=running_loss / step, miou=miou)

    miou, _ = compute_iou_from_confusion(hist)
    return running_loss / max(len(loader), 1), miou


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    hist = np.zeros((num_classes, num_classes), dtype=np.int64)

    pbar = tqdm(loader, desc="val", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        running_loss += float(loss.detach().cpu().item())
        hist += confusion_matrix_from_logits(logits, y, num_classes=num_classes, ignore_index=ignore_index)

    miou, _ = compute_iou_from_confusion(hist)
    return running_loss / max(len(loader), 1), miou


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="Cityscapes root folder containing leftImg8bit/ and gtFine/")
    ap.add_argument("--out_dir", type=str, default="outputs/cityscapes_unet")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--img_h", type=int, default=512)
    ap.add_argument("--img_w", type=int, default=1024)
    ap.add_argument("--base_channels", type=int, default=64)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()

    cfg = TrainConfig(
        data_root=args.data_root,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        img_h=args.img_h,
        img_w=args.img_w,
        base_channels=args.base_channels,
        amp=(not args.no_amp),
        device=args.device,
        seed=args.seed,
        log_every=args.log_every,
    )

    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data
    train_tf = SegTransform(size=(cfg.img_h, cfg.img_w), train=True)
    val_tf = SegTransform(size=(cfg.img_h, cfg.img_w), train=False, hflip_p=0.0)

    train_ds = CityscapesFineSegmentation(root=cfg.data_root, split="train", transforms=train_tf)
    val_ds = CityscapesFineSegmentation(root=cfg.data_root, split="val", transforms=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # Model
    model = UNet(num_classes=cfg.num_classes, base_channels=cfg.base_channels, bilinear=True).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.ignore_index)

    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_miou = -1.0
    t0 = time()
    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_miou = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler if use_amp else None,
            criterion=criterion,
            device=device,
            num_classes=cfg.num_classes,
            ignore_index=cfg.ignore_index,
            log_every=cfg.log_every,
        )
        va_loss, va_miou = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=cfg.num_classes,
            ignore_index=cfg.ignore_index,
        )

        elapsed = time() - t0
        print(
            f"epoch {epoch:03d}/{cfg.epochs} | "
            f"train loss {tr_loss:.4f} miou {tr_miou:.4f} | "
            f"val loss {va_loss:.4f} miou {va_miou:.4f} | "
            f"elapsed {elapsed/60:.1f}m"
        )

        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, best_miou, cfg)
        if va_miou > best_miou:
            best_miou = va_miou
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, best_miou, cfg)

    print(f"done. best val mIoU: {best_miou:.4f}")
    print(f"checkpoints: {str(out_dir.resolve())}")


if __name__ == "__main__":
    main()


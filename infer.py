from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.cityscapes_dataset import TRAINID_TO_COLOR, SegTransform
from src.models.unet import UNet
from src.utils.vis import colorize_mask, overlay


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (best.pt/last.pt)")
    ap.add_argument("--image", type=str, required=True, help="Path to an RGB image file")
    ap.add_argument("--out_dir", type=str, default="outputs/infer")
    ap.add_argument("--img_h", type=int, default=512)
    ap.add_argument("--img_w", type=int, default=1024)
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--alpha", type=float, default=0.5, help="Overlay alpha")
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt.get("cfg", {})
    num_classes = int(cfg.get("num_classes", 19))
    base_channels = int(cfg.get("base_channels", 64))

    model = UNet(num_classes=num_classes, base_channels=base_channels, bilinear=True).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    img = Image.open(args.image).convert("RGB")
    tf = SegTransform(size=(args.img_h, args.img_w), train=False, hflip_p=0.0)
    x, _dummy = tf(img, Image.fromarray(np.zeros((args.img_h, args.img_w), dtype=np.uint8)))
    x = x.unsqueeze(0).to(device)

    logits = model(x)
    pred = torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)  # (H,W)

    pred_color = colorize_mask(pred, TRAINID_TO_COLOR, ignore_index=255)

    # Also save overlay
    img_resized = img.resize((args.img_w, args.img_h), resample=Image.BILINEAR)
    over = overlay(np.array(img_resized), np.array(pred_color), alpha=float(args.alpha))

    pred_path = out_dir / "pred_mask.png"
    color_path = out_dir / "pred_color.png"
    overlay_path = out_dir / "overlay.png"

    Image.fromarray(pred, mode="L").save(pred_path)
    pred_color.save(color_path)
    Image.fromarray(over, mode="RGB").save(overlay_path)

    print(f"saved: {pred_path}")
    print(f"saved: {color_path}")
    print(f"saved: {overlay_path}")


if __name__ == "__main__":
    main()


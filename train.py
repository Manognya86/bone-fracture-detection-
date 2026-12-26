"""Teach RF-DETR where fractures are.

    python train.py                    # expects the folders that prepare_data.py wrote to data/

RF-DETR (Robinson et al., ICLR 2026, Apache 2.0) is a detection transformer on top of DINOv2. The small
model starts from weights trained on everyday photographs and is trained further on X-rays. It fits on
a laptop graphics card with 6 GB of memory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# X-rays are taken from any side and with different exposure, so the model should not care about either.
CHANGES = {
    "HorizontalFlip": {"p": 0.5},
    "VerticalFlip": {"p": 0.3},
    "Rotate": {"limit": 20, "border_mode": 0, "p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": 0.2, "contrast_limit": 0.25, "p": 0.5},
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/rfdetr"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--gather", type=int, default=4, help="batches per training step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--weights", help="a local copy of the RF-DETR small weights; downloaded if left out")
    p.add_argument("--resume", action="store_true", help="go on after an interruption, from last.ckpt in the output folder")
    a = p.parse_args()
    for stream in (sys.stdout, sys.stderr):    # the result tables need this on Windows
        stream.reconfigure(encoding="utf-8")

    from rfdetr import RFDETRSmall

    model = RFDETRSmall(num_classes=1, **({"pretrain_weights": a.weights} if a.weights else {}))
    model.train(
        dataset_dir=str(a.data), output_dir=str(a.out), epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.gather,
        lr=a.lr, lr_encoder=a.lr, warmup_epochs=1, lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.02},
        multi_scale=False, scale_jitter=False, aug_config=CHANGES, num_workers=a.workers, tensorboard=False,
        checkpoint_interval=100, seed=13, resume=str(a.out / "last.ckpt") if a.resume else None,
    )


if __name__ == "__main__":
    main()

"""Make the trained weights small enough for GitHub: without the training state and with half the digits.

    python shrink.py runs/rfdetr/checkpoint_best_total.pth weights/fracture-rfdetr-small.pth
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    saved = torch.load(source, map_location="cpu", weights_only=False)          # your own file, written by train.py
    small = {k: v.half() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in saved["model"].items()}
    # the training settings contain folder names of your computer; they are not needed for using the weights
    settings = {k: None if isinstance(v, (str, Path)) and ("/" in str(v) or "\\" in str(v)) else v for k, v in dict(saved.get("args") or {}).items()}
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": small, "args": settings} | {k: saved[k] for k in ("model_name", "class_names") if k in saved}, target)
    print(f"{source.stat().st_size / 1e6:.0f} MB -> {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

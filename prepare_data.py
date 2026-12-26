"""Turn FracAtlas into a clean training, validation and test set.

    python prepare_data.py path/to/FracAtlas.zip

FracAtlas (Abedeen et al., Scientific Data 2023, CC BY 4.0) has 4,083 X-rays of hands, legs, hips and
shoulders from three medical centers in Bangladesh. 719 of them are in the folder of fractures, and doctors have
marked the places.
Download it from https://doi.org/10.6084/m9.figshare.22363012

The authors give a split for the X-rays with fractures, and this script keeps it. Two things are fixed:

* 59 files of healthy X-rays are cut off and are left out.
* Some X-rays are in the set twice under different numbers, once for training and once for testing.
  Such a copy would make the test too easy, so it is taken out of the training set.

The healthy X-rays have no official split. They are divided in blocks of neighboring numbers, because
neighbors often show the same patient.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SEED, BLOCK, HEALTHY = 13, 25, {"test": 500, "valid": 300}
REPEAT = 4   # in training, X-rays with fractures are listed four times, so that they make up half of what the model sees


def fingerprint(path: Path) -> np.ndarray | None:
    """256 bits that hardly change when an image is saved again; None for a damaged file."""
    try:
        small = np.asarray(Image.open(path).convert("L").resize((17, 16), Image.BILINEAR), np.int16)
    except OSError:
        return None
    return (small[:, 1:] > small[:, :-1]).ravel()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("data"))
    a = p.parse_args()

    raw = a.out / "raw"
    if not (raw / "FracAtlas").exists():
        with zipfile.ZipFile(a.archive) as z:
            if any(n.startswith(("/", "\\")) or ".." in Path(n).parts for n in z.namelist()):
                raise SystemExit("unexpected paths in the archive")
            z.extractall(raw)
    root = raw / "FracAtlas"
    files = {f.name: f for d in ("Fractured", "Non_fractured") for f in sorted((root / "images" / d).glob("*.jpg"))}
    info = {r["image_id"]: r for r in csv.DictReader(open(root / "dataset.csv"))}
    marks = json.loads((root / "Annotations/COCO JSON/COCO_fracture_masks.json").read_text())

    prints = {n: fingerprint(f) for n, f in files.items()}
    damaged = sorted(n for n, h in prints.items() if h is None)
    split = {r["image_id"]: s for s in ("train", "valid", "test")
             for r in csv.DictReader(open(root / f"Utilities/Fracture Split/{s}.csv"))}

    healthy = [n for n in sorted(files) if n not in split and info[n]["fractured"] == "0" and n not in damaged]
    blocks = [healthy[i : i + BLOCK] for i in range(0, len(healthy), BLOCK)]
    random.Random(SEED).shuffle(blocks)
    for s, wanted in HEALTHY.items():
        for _ in range(wanted // BLOCK):
            split.update({n: s for n in blocks.pop()})
    split.update({n: "train" for b in blocks for n in b})

    names = [n for n in sorted(split) if n in files and n not in damaged]
    bits = np.stack([prints[n] for n in names]).astype(np.int16)
    apart = bits @ (1 - bits).T
    apart = apart + apart.T
    held_out = np.array([split[n] != "train" for n in names])
    copies = {n for n, row in zip(names, apart) if split[n] == "train" and (row[held_out] <= 10).any()}
    # the same between validation and test: the validation copy goes
    test = np.array([split[n] == "test" for n in names])
    copies |= {n for n, row in zip(names, apart) if split[n] == "valid" and (row[test] <= 10).any()}

    boxes, sizes = defaultdict(list), {}
    by_id = {i["id"]: i["file_name"] for i in marks["images"]}
    for m in marks["annotations"]:
        boxes[by_id[m["image_id"]]].append([float(v) for v in m["bbox"]])
    for s in ("train", "valid", "test"):
        folder = a.out / s
        folder.mkdir(parents=True, exist_ok=True)
        images, labels = [], []
        for n in names:
            if split[n] != s or n in copies:
                continue
            with Image.open(files[n]) as im:
                sizes[n] = im.size
            shutil.copyfile(files[n], folder / n)
            for _ in range(REPEAT if s == "train" and n in boxes else 1):
                images.append({"id": len(images) + 1, "file_name": n, "width": sizes[n][0], "height": sizes[n][1]})
                for b in boxes.get(n, []):
                    labels.append({"id": len(labels) + 1, "image_id": len(images), "category_id": 1, "bbox": b,
                                   "area": b[2] * b[3], "iscrowd": 0, "segmentation": []})
        out = {"images": images, "annotations": labels, "categories": [{"id": 1, "name": "fracture", "supercategory": "none"}]}
        (folder / "_annotations.coco.json").write_text(json.dumps(out))
        shown = {x["file_name"] for x in images}
        broken = shown & set(boxes)
        print(f"{s:5}  {len(shown):4} X-rays, {len(broken):3} with fractures ({sum(len(boxes[n]) for n in broken)} marked places), "
              f"{len(shown) - len(broken):4} healthy")
    print(f"left out: {len(damaged)} damaged files, {len(copies)} copies of held-out X-rays")


if __name__ == "__main__":
    main()

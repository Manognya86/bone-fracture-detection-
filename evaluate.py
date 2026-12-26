"""Measure the detector and the 2023 rule on the same X-rays, none of which was used for training.

    python evaluate.py --weights runs/rfdetr/checkpoint_best_total.pth

Every setting that needs a choice is chosen on the validation set. The test set is only used once,
for the numbers that are reported.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

import rule_2023


def read(folder: Path) -> list[dict]:
    raw = json.loads((folder / "_annotations.coco.json").read_text())
    marked: dict[int, list] = {}
    for a in raw["annotations"]:
        x, y, w, h = a["bbox"]
        marked.setdefault(a["image_id"], []).append((x, y, x + w, y + h))
    return [{"id": i["id"], "path": folder / i["file_name"], "boxes": marked.get(i["id"], [])} for i in raw["images"]]


def overlap(a, b) -> float:
    """Shared area divided by the area both cover together (IoU)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def predict(model, items: list[dict], batch: int) -> list[list[tuple]]:
    """(left, top, right, bottom, confidence) for everything the detector considers, best first."""
    out = []
    for i in range(0, len(items), batch):
        images = [Image.open(x["path"]).convert("RGB") for x in items[i : i + batch]]
        found = model.predict(images, threshold=0.001)
        for f in found if isinstance(found, list) else [found]:
            order = np.argsort(-f.confidence)[:100]
            out.append([(*map(float, f.xyxy[k]), float(f.confidence[k])) for k in order])
    return out


def precision_at_iou(items: list[dict], found: list[list[tuple]]) -> dict:
    """The usual detection score, computed by the COCO tools."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth, marks = COCO(), []
    for x in items:
        marks += [{"image_id": x["id"], "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                   "area": (b[2] - b[0]) * (b[3] - b[1]), "iscrowd": 0} for b in x["boxes"]]
    truth.dataset = {"images": [{"id": x["id"]} for x in items], "categories": [{"id": 1, "name": "fracture"}],
                     "annotations": [m | {"id": n + 1} for n, m in enumerate(marks)]}
    guesses = [{"image_id": x["id"], "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": b[4]}
               for x, f in zip(items, found) for b in f]
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        e = COCOeval(truth, truth.loadRes(guesses), "bbox")
        e.evaluate(), e.accumulate(), e.summarize()
    return {"ap50": float(e.stats[1]), "ap50_95": float(e.stats[0])}


def interval(hits: int, n: int) -> list[float]:
    """95 % confidence interval of a share (Wilson)."""
    if n == 0:
        return [0.0, 1.0]
    z, p = 1.96, hits / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return [mid - half, mid + half]


def decide(items: list[dict], found: list[list[tuple]]) -> dict:
    """What a doctor would see: which X-rays are flagged, and which marked places are found."""
    broken = [bool(x["boxes"]) for x in items]
    flagged = [bool(f) for f in found]
    tp, tn = sum(b and f for b, f in zip(broken, flagged)), sum(not b and not f for b, f in zip(broken, flagged))
    places = [(b, f) for x, f in zip(items, found) for b in x["boxes"]]
    half = sum(any(overlap(b, g) >= 0.5 for g in f) for b, f in places)
    touched = sum(any(overlap(b, g) >= 0.1 for g in f) for b, f in places)
    n, healthy = sum(broken), len(items) - sum(broken)
    return {"sensitivity": tp / n, "sensitivity_ci": interval(tp, n), "specificity": tn / healthy, "specificity_ci": interval(tn, healthy),
            "balanced_accuracy": (tp / n + tn / healthy) / 2, "flagged_broken": tp, "broken": n, "cleared_healthy": tn, "healthy": healthy,
            "places": len(places), "places_iou50": half / len(places), "places_iou10": touched / len(places),
            "marks_per_healthy": sum(len(f) for b, f in zip(broken, found) if not b) / healthy}


def area_under_curve(items: list[dict], found: list[list[tuple]]) -> float:
    top = np.array([f[0][4] if f else 0.0 for f in found])
    broken = np.array([bool(x["boxes"]) for x in items])
    a, b = top[broken], top[~broken]
    return float(((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, help="only the first X-rays, for a quick try")
    a = p.parse_args()

    from rfdetr import RFDETRSmall

    model = RFDETRSmall(num_classes=1, pretrain_weights=a.weights)
    sets = {s: read(a.data / s)[: a.limit] for s in ("valid", "test")}
    found = {s: predict(model, x, a.batch) for s, x in sets.items()}

    def keep(s: str, least: float) -> list[list[tuple]]:
        return [[b for b in f if b[4] >= least] for f in found[s]]

    grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
    scores = [decide(sets["valid"], keep("valid", t))["balanced_accuracy"] for t in grid]
    least = float(grid[int(np.argmax(scores))])

    new = decide(sets["test"], keep("test", least)) | precision_at_iou(sets["test"], found["test"]) | {
        "auc": area_under_curve(sets["test"], found["test"]), "threshold": least}
    boxes_2023 = [[(*b, 1.0) for b in rule_2023.find_fractures(Image.open(x["path"]))] for x in sets["test"]]
    old = decide(sets["test"], boxes_2023)
    if any(boxes_2023):
        old |= precision_at_iou(sets["test"], boxes_2023)

    a.out.mkdir(parents=True, exist_ok=True)
    report = {"test_xrays": len(sets["test"]), "rf_detr": new, "rule_2023": old}
    (a.out / "results.json").write_text(json.dumps(report, indent=1))
    (a.out / "test_boxes.json").write_text(json.dumps(
        {x["path"].name: {"marked": x["boxes"], "found": [[round(v, 4) for v in b] for b in f if b[4] >= 0.05], "rule_2023": [b[:4] for b in o]}
         for x, f, o in zip(sets["test"], found["test"], boxes_2023)}))

    rows = [("X-rays with a fracture that are flagged", "sensitivity"), ("Healthy X-rays that are left alone", "specificity"),
            ("Marked places found (IoU 0.5)", "places_iou50"), ("Average precision (AP50)", "ap50")]
    print(f"{len(sets['test'])} X-rays the model has never seen, {new['broken']} of them with a fracture\n")
    print(f"{'':42}{'rule 2023':>10}{'RF-DETR':>10}")
    for text, key in rows:
        print(f"{text:42}{old.get(key, 0):10.1%}{new[key]:10.1%}")
    print(f"\nArea under the curve {new['auc']:.3f}, confidence needed for a mark {least:.2f} (chosen on the validation set)")


if __name__ == "__main__":
    main()

"""The method of the first version (2023), kept so that it can be compared with the new one.

A ridge regression predicts one brightness threshold for the whole X-ray. The image is cut at that
threshold, the widest bright stretch of every row is taken as bone, and a box is drawn wherever that
width jumps by more than 15 pixels. Steps and constants are the ones in `v1/main.py`.

`v1/ridge_model` was trained on 27 X-rays. Its numbers are stored here as `v1/ridge_2023.npz`, so no
pickle file has to be opened.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SMALL = (155, 284)          # size the regression works on, width x height
LONG_SIDE = 284             # larger X-rays are scaled to this; the size with the best result on the validation set


def threshold_for(image: Image.Image) -> int:
    ridge = np.load(HERE / "v1" / "ridge_2023.npz", allow_pickle=False)
    buffer = io.BytesIO()
    image.convert("RGB").resize(SMALL, Image.NEAREST).save(buffer, "JPEG")
    small = cv2.imdecode(np.frombuffer(buffer.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    return int(small.astype(np.float64).ravel() @ ridge["coef"] + ridge["intercept"])


def widest_stretches(mask: np.ndarray) -> list[tuple[int, int, int]]:
    """For each row: (row, first column, last column) of the widest bright stretch."""
    lines = []
    for r, row in enumerate(mask):
        change = np.diff(row.astype(np.int16))
        begin, end = np.where(change == 255)[0], np.where(change == -255)[0]
        pairs = list(zip(begin.tolist(), end.tolist()))
        if pairs:
            a, b = sorted(pairs, key=lambda p: p[1] - p[0])[-1]
            lines.append((r, a, b))
    return lines


def find_fractures(image: Image.Image) -> list[tuple[float, float, float, float]]:
    """Boxes (left, top, right, bottom) in pixels of the given image."""
    scale = min(1.0, LONG_SIDE / max(image.size))
    work = image.convert("RGB").resize([round(s * scale) for s in image.size], Image.BILINEAR) if scale < 1 else image.convert("RGB")
    gray = cv2.medianBlur(cv2.cvtColor(np.asarray(work), cv2.COLOR_RGB2GRAY), 5)
    _, mask = cv2.threshold(gray, threshold_for(image), 255, cv2.THRESH_BINARY)

    lines, points = widest_stretches(mask), []
    for i in range(1, len(lines) - 3):
        before, after = lines[i - 3], lines[i + 3]
        jump = abs((after[2] - after[1]) - (before[2] - before[1]))
        if jump > 15 and (not points or abs(points[-1][0] - jump) > 2):
            points.append((jump, lines[i]))

    boxes = []
    for a, b in zip(points[::2], points[1::2]):
        x1, y1, x2, y2 = a[1][1] - 40, a[1][0] - 40, b[1][2] + 40, b[1][0] + 40
        left, right = sorted((x1, x2))
        w, h = work.size
        boxes.append(tuple(float(v / scale) for v in (max(0, left), max(0, y1), min(w, right), min(h, y2))))
    return boxes

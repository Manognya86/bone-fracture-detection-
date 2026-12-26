"""python -m pytest tests        No model and no X-rays are needed."""
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402
import evaluate  # noqa: E402
import prepare_data  # noqa: E402
import rule_2023  # noqa: E402


def bone(crack: bool) -> Image.Image:
    """A bright vertical bar on a dark ground. With a crack it is suddenly much wider for a few rows."""
    x = np.full((284, 155, 3), 20, np.uint8)
    x[:, 60:90] = 230
    if crack:
        x[120:150, 20:140] = 230
    return Image.fromarray(x)


def test_overlap():
    assert evaluate.overlap((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert evaluate.overlap((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert evaluate.overlap((0, 0, 10, 10), (10, 0, 20, 10)) == 0


def test_confidence_interval():
    low, high = evaluate.interval(8, 10)                    # values from the literature for 8 of 10
    assert low == pytest.approx(0.490, abs=0.001) and high == pytest.approx(0.943, abs=0.001)


def test_decisions_are_counted_correctly():
    items = [{"id": 0, "boxes": [(0, 0, 10, 10)]}, {"id": 1, "boxes": [(0, 0, 10, 10), (50, 50, 60, 60)]}, {"id": 2, "boxes": []}, {"id": 3, "boxes": []}]
    found = [[(0, 0, 10, 9, 0.9)], [], [(1, 1, 5, 5, 0.6)], []]
    d = evaluate.decide(items, found)
    assert (d["sensitivity"], d["specificity"], d["balanced_accuracy"]) == (0.5, 0.5, 0.5)
    assert (d["places"], d["places_iou50"], d["marks_per_healthy"]) == (3, pytest.approx(1 / 3), 0.5)
    assert evaluate.area_under_curve(items, found) == pytest.approx(0.625)


def test_average_precision_of_a_perfect_detector():
    items = [{"id": k, "boxes": [(5.0, 5.0, 50.0 + k, 60.0)]} for k in range(3)] + [{"id": 3, "boxes": []}]
    found = [[(*b, 0.9) for b in x["boxes"]] for x in items]
    assert evaluate.precision_at_iou(items, found)["ap50_95"] == pytest.approx(1)


def test_the_2023_rule_marks_a_sudden_change_in_width():
    assert rule_2023.widest_stretches(np.uint8([[0, 0, 255, 255, 0, 255, 0]])) == [(0, 1, 3)]
    assert rule_2023.find_fractures(bone(crack=False)) == []
    boxes = rule_2023.find_fractures(bone(crack=True))
    assert boxes and all(0 <= a <= c <= 155 and 0 <= b <= d <= 284 for a, b, c, d in boxes)


def test_copies_of_an_xray_are_recognized(tmp_path):
    x = bone(True).resize((300, 400))
    x.save(tmp_path / "a.jpg", quality=95)
    x.save(tmp_path / "b.jpg", quality=60)
    x.rotate(20).save(tmp_path / "c.jpg")
    (tmp_path / "d.jpg").write_bytes((tmp_path / "a.jpg").read_bytes()[:900])
    a, b, c = (prepare_data.fingerprint(tmp_path / f"{n}.jpg") for n in "abc")
    assert (a != b).sum() <= 12 < (a != c).sum()
    assert prepare_data.fingerprint(tmp_path / "d.jpg") is None                     # cut off


def test_several_frames_around_one_place_become_one():
    marks = [{"box": [10, 10, 50, 50], "confidence": 0.3}, {"box": [12, 8, 52, 49], "confidence": 0.8}, {"box": [20, 20, 30, 30], "confidence": 0.1}, {"box": [100, 10, 140, 50], "confidence": 0.2}]
    assert [m["confidence"] for m in app.one_per_place(marks)] == [0.8, 0.2]


def test_the_web_page(monkeypatch):
    from fastapi.testclient import TestClient

    found = SimpleNamespace(xyxy=np.array([[1, 2, 30, 40], [50, 60, 90, 99]], np.float32), confidence=np.array([0.2, 0.8], np.float32))
    monkeypatch.setattr(app, "model", SimpleNamespace(predict=lambda image, threshold: found))
    web, data = TestClient(app.app), io.BytesIO()
    bone(True).save(data, "PNG")
    assert "Bone fracture detection" in web.get("/").text
    reply = web.post("/find", files={"xray": ("a.png", data.getvalue())}).json()
    assert (reply["width"], reply["height"]) == (155, 284) and [m["confidence"] for m in reply["marks"]] == [0.8, 0.2]
    assert web.post("/find", files={"xray": ("a.txt", b"not an image")}).status_code == 400
    assert web.get("/examples/..%2Fapp.py").status_code == 404

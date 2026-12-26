"""A small web page for trying the detector on your own computer.

    python app.py            then open http://127.0.0.1:8000

The X-ray never leaves the computer. This is a study project and not a medical device.
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
app, model = FastAPI(title="Bone fracture detection"), None


def one_per_place(marks: list[dict]) -> list[dict]:
    """The detector often draws several frames around the same place. Only the surest one stays."""
    kept = []
    for m in sorted(marks, key=lambda m: -m["confidence"]):
        a, b, c, d = m["box"]
        for k in kept:
            e, f, g, h = k["box"]
            shared = max(0.0, min(c, g) - max(a, e)) * max(0.0, min(d, h) - max(b, f))
            if shared >= 0.5 * min((c - a) * (d - b), (g - e) * (h - f)):
                break
        else:
            kept.append(m)
    return kept


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return (HERE / "page.html").read_text(encoding="utf8")


@app.get("/examples/{name}")
def example(name: str) -> FileResponse:
    path = HERE / "examples" / Path(name).name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/examples")
def examples() -> list[str]:
    return sorted(p.name for p in (HERE / "examples").glob("*.jpg"))


@app.post("/find")
async def find(xray: UploadFile = File(...)) -> dict:
    """Marks with a confidence from 0 to 1; the page decides which of them it shows."""
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(await xray.read()))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "This file is not an image.")
    start = time.perf_counter()
    found = model.predict(image, threshold=0.05)
    took = time.perf_counter() - start
    marks = one_per_place([{"box": [round(float(v), 1) for v in b], "confidence": round(float(c), 3)} for b, c in zip(found.xyxy, found.confidence)])
    return {"width": image.width, "height": image.height, "marks": marks, "milliseconds": round(took * 1000)}


def main() -> None:
    global model
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(HERE / "weights" / "fracture-rfdetr-small.pth"))
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    from rfdetr import RFDETRSmall

    model = RFDETRSmall(num_classes=1, pretrain_weights=a.weights)
    model.predict(Image.new("RGB", (512, 512)), threshold=0.5)      # the first call is slow, so do it now
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

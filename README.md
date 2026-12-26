# Bone fracture detection

Finds fractures in X-rays and marks the place. Version 2 replaces the hand-written rule of 2023 with a detector that learned from 3,040 X-rays,
and measures both on 563 X-rays that neither has seen before.

![Four X-rays from the test set. White: marked by a doctor. Yellow: found by the detector.](results/examples.jpg)

*X-rays from the test set. White frame: marked by a doctor. Yellow frame: found by the detector, with its confidence.*

> **This is a study project and not a medical device.** It misses fractures. It does not replace a doctor.

## Result

563 X-rays, 63 of them with a fracture. In brackets: the 95% confidence interval.

| | Rule of 2023 | RF-DETR, version 2 |
|---|---:|---:|
| X-rays with a fracture that are flagged | 100% (94–100%) | **89%** (79–95%) |
| Healthy X-rays that are left alone | 1% (0–2%) | **81%** (77–84%) |
| Marks on a healthy X-ray, on average | 6.4 | **0.34** |
| Marked places found, half of the area shared (IoU 0.5) | 0% | **55%** |
| Average precision (AP50) | 0% | **39%** |
| Area under the ROC curve | – | **0.94** |

The old rule flags almost every X-ray, healthy or not, so its alarm says nothing. The detector marks a place from a confidence of 7% on.
That sounds low, but this limit gave the best balance between missed fractures and false alarms on the validation set. The test set was used once, for this table.

## Try it

```bash
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:8000>, drop an X-ray or click one of the examples, and move the slider to decide how sure the detector has to be.
When it draws several frames around the same place, the page shows only the surest one.
The trained weights are in this repository. Nothing leaves your computer.

## How it was made

1. **Data.** [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012) has 4,083 X-rays of hands, legs, hips and shoulders from three medical centers in Bangladesh.
   Doctors marked the fractures. `prepare_data.py` turns the archive into three sets.

   | | X-rays | with fractures |
   |---|---:|---:|
   | Training | 3,040 | 556 |
   | Validation | 382 | 82 |
   | Test | 563 | 63 |

2. **Cleaning.** 59 files are cut off and were left out. 39 training X-rays were copies of X-rays that are kept for validation or testing, only with another number.
   A model can remember a copy, and then the test looks better than it should. So they were taken out as well.
3. **Training.** [RF-DETR](https://github.com/roboflow/rf-detr) small starts with weights from everyday photographs and learns for 10 rounds, about 50 minutes on a laptop with an RTX 4050 (6 GB).
4. **Measuring.** `evaluate.py` compares the detector with `rule_2023.py`, the rule of the first version in a form that can be measured.

```bash
python prepare_data.py FracAtlas.zip          # writes data/
python train.py                               # writes runs/rfdetr/
python evaluate.py --weights runs/rfdetr/checkpoint_best_total.pth
python -m pytest tests
```

## Limits

* It misses 7 of the 63 X-rays with a fracture in the test set. Four of these 7 show a foot, where the bones are small.
* About one in five healthy X-rays gets a mark. A mark means "look here", not "broken".
* All X-rays come from three medical centers in one country. On X-rays from other machines it can be worse.
* It has only seen hands, legs, hips and shoulders. It knows nothing about ribs, spines or skulls.
* The test set has only 63 X-rays with a fracture, so the intervals are wide.

## Version 1, October 2023

The first version measured the width of the bone in every row of the picture and drew a box where the width changed suddenly. It is still here, in [`v1/`](v1/).

## Credits

* X-rays: Abedeen et al., [FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs](https://www.nature.com/articles/s41597-023-02432-4), Scientific Data 2023, CC BY 4.0. The examples in this repository are from this collection; frames were added.
* Detector: [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow, Apache 2.0

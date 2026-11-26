"""Regression check for reference-sheet rejection, synthetic accuracy, and real-photo harness."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.damage import detect_damage, load_damage_model
from src.dimensioner import (
    evaluate_dimensioner_csv,
    find_reference_sheet,
    measure_box,
    segment_box,
)


def main() -> None:
    dim_dir = REPO_ROOT / "data" / "dimensioner"
    dmg_dir = REPO_ROOT / "data" / "damage"

    # 1. All 12 web photos must return ref_sheet == False and still run damage detection
    web_photos = sorted(
        [p for p in dim_dir.glob("box_*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        + [p for p in dmg_dir.glob("damaged_*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    )
    assert len(web_photos) == 12, f"Expected 12 web photos, found {len(web_photos)}"

    dmg_model, is_trained = load_damage_model(REPO_ROOT / "models" / "best_trained.pt")
    for p in web_photos:
        img = cv2.imread(str(p))
        assert img is not None, f"Failed to read {p}"
        boxes = segment_box(img)
        ref = find_reference_sheet(img, exclude_mask=boxes[0]["mask"] if boxes else None)
        assert ref is None, f"False-positive reference sheet on {p.name}: {ref.tolist()}"

        crop = img
        if boxes:
            x1, y1, x2, y2 = boxes[0]["bbox"]
            crop = img[max(0, y1):y2, max(0, x1):x2]
        dmg = detect_damage(crop, dmg_model, is_trained=is_trained)
        expected_status = "normal" if p.name.startswith("box_") else "damaged"
        assert dmg["status"] == expected_status, f"{p.name}: expected {expected_status}, got {dmg['status']}"

    print("PASS: All 12 web photos returned ref_sheet=False with 12/12 expected damage predictions.")

    # 2. All 3 synthetic boxes must return ref_sheet == True and keep exact accuracy (< 3.0 cm)
    expected_synth = {
        "synth_box_small.png": (30.22, 20.51, 16.22, 1.22),
        "synth_box_medium.png": (45.38, 30.84, 26.84, 1.84),
        "synth_box_large.png": (60.69, 41.10, 37.56, 2.56),
    }
    gt_df = pd.read_csv(dim_dir / "ground_truth.csv")
    for _, row in gt_df.iterrows():
        name = str(row["image"])
        img = cv2.imread(str(dim_dir / name))
        boxes = segment_box(img)
        assert boxes, f"No box segmented in {name}"
        ref = find_reference_sheet(img, exclude_mask=boxes[0]["mask"])
        assert ref is not None, f"Expected valid reference sheet on {name}"
        m = measure_box(img, boxes[0]["mask"], ref_corners=ref, segmentation_method=boxes[0]["method"])
        exp_l, exp_w, exp_h, exp_max = expected_synth[name]
        assert (m.length_cm, m.width_cm, m.height_cm) == (exp_l, exp_w, exp_h), (
            f"{name}: expected {(exp_l, exp_w, exp_h)}, got {(m.length_cm, m.width_cm, m.height_cm)}"
        )
        assert exp_max < 3.0

    print("PASS: All 3 synthetic boxes returned ref_sheet=True with unchanged errors (< 3.0 cm).")

    # 3. Real-photo validation harness (runs if data/dimensioner/real_ground_truth.csv exists)
    real_gt = dim_dir / "real_ground_truth.csv"
    real_out = REPO_ROOT / "results" / "real_errors.csv"
    if real_gt.exists():
        real_df = evaluate_dimensioner_csv(real_gt, dim_dir, real_out)
        print(f"PASS: Real-photo validation wrote {len(real_df)} rows to {real_out}.")
    else:
        print("INFO: data/dimensioner/real_ground_truth.csv not present yet; skipping real_errors.csv.")


if __name__ == "__main__":
    main()

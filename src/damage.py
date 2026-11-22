"""Box damage detection and evaluation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO


_REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINED_WEIGHTS = _REPO_ROOT / "models" / "best_trained.pt"
DEFAULT_DAMAGE_WEIGHTS = _REPO_ROOT / "runs" / "detect" / "damage" / "weights" / "best.pt"
PRETRAINED_PACK_WEIGHTS = _REPO_ROOT / "models" / "best.pt"


def load_damage_model(weights_path: str | Path | None = None) -> tuple[YOLO, bool]:
    """Load trained YOLOv11 damage detector weights.

    Returns (model, is_trained_damage_model). Checks explicit weights_path,
    models/best_trained.pt, runs/detect/damage/weights/best.pt, and
    models/best.pt before falling back to pretrained yolo11n.pt.
    """
    if weights_path is not None and Path(weights_path).exists():
        return YOLO(str(weights_path)), True

    if TRAINED_WEIGHTS.exists():
        return YOLO(str(TRAINED_WEIGHTS)), True

    if DEFAULT_DAMAGE_WEIGHTS.exists():
        return YOLO(str(DEFAULT_DAMAGE_WEIGHTS)), True

    if PRETRAINED_PACK_WEIGHTS.exists():
        return YOLO(str(PRETRAINED_PACK_WEIGHTS)), True

    return YOLO("yolo11n.pt"), False


def detect_damage(
    crop_image: np.ndarray,
    model: YOLO,
    conf: float = 0.25,
    is_trained: bool = True,
) -> dict[str, Any]:
    """Run damage detection on a cropped box image.

    Returns a dict with:
      - status: "damaged", "normal", or "untrained_fallback"
      - detections: list of {"bbox": [x1, y1, x2, y2], "label": str, "conf": float}
    """
    results = model.predict(crop_image, conf=conf, verbose=False)
    detections: list[dict[str, Any]] = []

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        names = results[0].names
        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item())
            label = str(names.get(cls_id, cls_id))
            x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[idx].cpu().numpy()]
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "label": label,
                    "conf": round(float(boxes.conf[idx].item()), 4),
                }
            )

    if not is_trained:
        status = "untrained_fallback (run 02_damage_training.ipynb for damage weights)"
    elif any("damag" in d["label"].lower() for d in detections):
        status = "damaged"
    else:
        status = "normal"

    return {"status": status, "detections": detections}


def evaluate_damage(
    model: YOLO,
    data_yaml: str | Path,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Evaluate a trained damage model on the specified split (test by default).

    Returns per-class precision, recall, and mAP50.
    """
    metrics = model.val(data=str(data_yaml), split=split, verbose=False)
    names = metrics.names
    rows: list[dict[str, Any]] = []

    p_arr = getattr(metrics.box, "p", [])
    r_arr = getattr(metrics.box, "r", [])
    ap50_arr = getattr(metrics.box, "ap50", [])

    for idx, cls_id in enumerate(metrics.box.ap_class_index):
        cls_name = str(names.get(int(cls_id), int(cls_id)))
        rows.append(
            {
                "class": cls_name,
                "precision": round(float(p_arr[idx]), 4),
                "recall": round(float(r_arr[idx]), 4),
                "mAP50": round(float(ap50_arr[idx]), 4),
            }
        )

    return rows

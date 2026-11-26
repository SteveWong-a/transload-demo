"""Gradio demo app: single-photo box dimensioning + damage detection."""

import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.damage import detect_damage, load_damage_model
from src.dimensioner import find_reference_sheet, measure_box, segment_box

DAMAGE_MODEL, IS_TRAINED_DAMAGE = load_damage_model()


def process_photo(image_rgb: np.ndarray):
    if image_rgb is None:
        return None, "Please upload a photo."

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    boxes = segment_box(image_bgr)
    if not boxes:
        return image_rgb, "No boxes detected in the image."

    vis = image_rgb.copy()
    ref_corners = find_reference_sheet(image_bgr, exclude_mask=boxes[0]["mask"])
    lines = []

    for i, det in enumerate(boxes):
        mask = det["mask"]
        overlay = vis.copy()
        overlay[mask] = (0, 180, 255)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

        x1, y1, x2, y2 = det["bbox"]
        crop = image_bgr[max(0, y1):y2, max(0, x1):x2]
        dmg = detect_damage(crop, DAMAGE_MODEL, is_trained=IS_TRAINED_DAMAGE)
        for d in dmg["detections"]:
            dx1, dy1, dx2, dy2 = d["bbox"]
            cv2.rectangle(vis, (x1 + dx1, y1 + dy1), (x1 + dx2, y1 + dy2), (255, 50, 50), 2)

        try:
            m = measure_box(image_bgr, mask, ref_corners=ref_corners, segmentation_method=det["method"])
            dim_text = (
                f"Box {i}: {m.length_cm} x {m.width_cm} x {m.height_cm} cm "
                f"({m.length_in} x {m.width_in} x {m.height_in} in) | "
                f"DIM: {m.dim_weight_lb} lb | Status: ok | Damage: {dmg['status']}"
            )
        except ValueError:
            dim_text = f"Box {i}: Status: no_valid_reference | Damage: {dmg['status']}"
        lines.append(dim_text)

    return vis, "\n".join(lines)


demo = gr.Interface(
    fn=process_photo,
    inputs=gr.Image(type="numpy", label="Upload Box Photo (with 8.5 x 11 in reference sheet)"),
    outputs=[gr.Image(type="numpy", label="Segmented & Annotated Output"), gr.Textbox(label="Per-Box Results")],
    title="transload Demo: 3D Box Dimensioner + Damage Detection",
)

if __name__ == "__main__":
    demo.launch()

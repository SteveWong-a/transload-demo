"""Box segmentation and 3D dimensioning from a single image."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

# Standard US letter sheet: 8.5 x 11 inches in centimeters
LETTER_WIDTH_CM = 8.5 * 2.54   # 21.59 cm
LETTER_LENGTH_CM = 11.0 * 2.54  # 27.94 cm
CM_PER_INCH = 2.54
COCO_PERSON_CLASS_ID = 0


@dataclass
class BoxMeasurement:
    """Measured dimensions and metadata for a single box."""

    length_cm: float
    width_cm: float
    height_cm: float
    length_in: float
    width_in: float
    height_in: float
    dim_weight_lb: float
    px_per_cm: float
    mask: np.ndarray
    bbox_xyxy: tuple[int, int, int, int]
    ref_corners: np.ndarray | None = None
    segmentation_method: str = "yolo11n-seg"


def dim_weight(
    length_cm: float,
    width_cm: float,
    height_cm: float,
    divisor: float = 194.0,
) -> float:
    """Compute domestic US LTL dimensional weight in pounds.

    DIM weight = (L_in * W_in * H_in) / 194.
    """
    l_in = length_cm / CM_PER_INCH
    w_in = width_cm / CM_PER_INCH
    h_in = height_cm / CM_PER_INCH
    return float((l_in * w_in * h_in) / divisor)


def _load_yolo_seg(model_path: str = "yolo11n-seg.pt") -> Any:
    from ultralytics import YOLO

    return YOLO(model_path)


def _fallback_box_mask(image_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Fallback contour-based box segmentation when COCO YOLO11-seg finds no object."""
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    ref_quad = find_reference_sheet(image_bgr)

    # 1. Prefer foreground saturation mask (separates brown/colored cardboard from neutral floor)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = cv2.inRange(hsv, np.array([0, 25, 40]), np.array([180, 255, 255]))
    if ref_quad is not None:
        cv2.fillPoly(sat_mask, [ref_quad.astype(np.int32)], 0)
    k_sat = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, k_sat, iterations=1)
    sat_contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sat_cands = [c for c in sat_contours if 0.02 * img_area < cv2.contourArea(c) < 0.75 * img_area]
    if sat_cands:
        best = max(sat_cands, key=cv2.contourArea)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [best], -1, 1, thickness=-1)
        x, y, bw, bh = cv2.boundingRect(best)
        return mask.astype(bool), (x, y, x + bw, y + bh)

    # 2. Edge-based fallback for neutral-colored boxes
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 120)
    if ref_quad is not None:
        cv2.fillPoly(edges, [ref_quad.astype(np.int32)], 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.02 * img_area < area < 0.75 * img_area):
            continue
        _, _, bw, bh = cv2.boundingRect(c)
        if bw > 0.92 * w and bh < 0.5 * h:
            continue
        candidates.append(c)

    if not candidates:
        return None

    best = max(candidates, key=cv2.contourArea)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [best], -1, 1, thickness=-1)
    x, y, bw, bh = cv2.boundingRect(best)
    return mask.astype(bool), (x, y, x + bw, y + bh)


def segment_box(
    image_bgr: np.ndarray,
    model: Any | None = None,
    conf: float = 0.25,
    max_boxes: int = 5,
) -> list[dict[str, Any]]:
    """Segment box candidates in an image using pretrained YOLO11-seg.

    Returns a list of dicts with keys: mask (bool HxW), bbox (x1, y1, x2, y2),
    conf (float), label (str), method (str).
    """
    if model is None:
        model = _load_yolo_seg("yolo11n-seg.pt")

    h, w = image_bgr.shape[:2]
    results = model.predict(image_bgr, conf=conf, verbose=False)
    detections: list[dict[str, Any]] = []

    if results and results[0].masks is not None:
        res = results[0]
        masks = res.masks.data.cpu().numpy()
        boxes = res.boxes
        names = res.names
        for idx in range(len(masks)):
            cls_id = int(boxes.cls[idx].item())
            if cls_id == COCO_PERSON_CLASS_ID:
                continue
            mask_resized = cv2.resize(masks[idx], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
            x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[idx].cpu().numpy()]
            detections.append(
                {
                    "mask": mask_resized,
                    "bbox": (x1, y1, x2, y2),
                    "conf": float(boxes.conf[idx].item()),
                    "label": str(names.get(cls_id, cls_id)),
                    "method": "yolo11n-seg",
                }
            )

    detections.sort(key=lambda d: float(d["mask"].sum()), reverse=True)
    if detections:
        return detections[:max_boxes]

    fallback = _fallback_box_mask(image_bgr)
    if fallback is not None:
        mask, bbox = fallback
        return [
            {
                "mask": mask,
                "bbox": bbox,
                "conf": 0.5,
                "label": "box_candidate",
                "method": "opencv_fallback",
            }
        ]
    return []


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 convex quad points clockwise as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    cx, cy = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    # Sort clockwise in image coordinates (y down: -pi..pi -> top-left is around -3pi/4)
    cw = pts[np.argsort(angles)]
    # Rotate so the point with smallest (x + y) is first (top-left)
    tl_idx = int(np.argmin(cw.sum(axis=1)))
    return np.roll(cw, -tl_idx, axis=0).astype(np.float32)


def _has_clear_floor_border(
    gray: np.ndarray,
    quad: np.ndarray,
    min_contrast: float = 25.0,
) -> bool:
    """Verify the candidate sheet is brighter than the surrounding floor border."""
    h, w = gray.shape[:2]
    poly = quad.astype(np.int32)
    inner_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(inner_mask, [poly], 1)

    k_inner = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k_outer = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dilated_small = cv2.dilate(inner_mask, k_inner)
    dilated_large = cv2.dilate(inner_mask, k_outer)
    border_ring = (dilated_large > 0) & (dilated_small == 0)

    if not np.any(inner_mask > 0) or not np.any(border_ring):
        return False

    interior_mean = float(gray[inner_mask > 0].mean())
    border_mean = float(gray[border_ring].mean())
    return (interior_mean - border_mean) >= min_contrast


def find_reference_sheet(
    image_bgr: np.ndarray,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Detect a white US letter-size reference sheet (8.5 x 11 in) on the floor.

    A valid sheet must be a convex 4-corner quad fully inside the image (not
    touching the image border), with plausible area, side ratios, and a clear
    contrast border against the floor.

    Returns 4 ordered corner points (4, 2) float32 or None if not found.
    """
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # White paper: low saturation, high value
    white_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 65, 255]))
    if exclude_mask is not None:
        white_mask[exclude_mask.astype(bool)] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    border_margin = 2.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.005 * img_area or area > 0.25 * img_area:
            continue

        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bx <= 1 or by <= 1 or (bx + bw) >= (w - 1) or (by + bh) >= (h - 1):
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.015 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        quad = _order_quad_corners(approx)
        if (
            quad[:, 0].min() < border_margin
            or quad[:, 1].min() < border_margin
            or quad[:, 0].max() > (w - 1 - border_margin)
            or quad[:, 1].max() > (h - 1 - border_margin)
        ):
            continue

        e01 = float(np.linalg.norm(quad[1] - quad[0]))
        e12 = float(np.linalg.norm(quad[2] - quad[1]))
        e23 = float(np.linalg.norm(quad[3] - quad[2]))
        e30 = float(np.linalg.norm(quad[0] - quad[3]))
        if min(e01, e12, e23, e30) < 15.0:
            continue

        # Opposite sides must be reasonably matched; adjacent aspect must be plausible
        if min(e01, e23) / max(e01, e23) < 0.55 or min(e12, e30) / max(e12, e30) < 0.55:
            continue
        avg_a = 0.5 * (e01 + e23)
        avg_b = 0.5 * (e12 + e30)
        aspect = max(avg_a, avg_b) / max(min(avg_a, avg_b), 1e-6)
        if not (1.05 <= aspect <= 3.5):
            continue

        if not _has_clear_floor_border(gray, quad):
            continue

        if area > best_area:
            best_area = area
            best_quad = quad

    return best_quad


def measure_box(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    ref_corners: np.ndarray | None = None,
    px_per_cm_target: float = 10.0,
    segmentation_method: str = "yolo11n-seg",
) -> BoxMeasurement:
    """Approach 1: Measure box L x W x H using a floor-plane letter-sheet homography.

    1. Locate the 8.5 x 11 in reference sheet if ref_corners is not provided.
    2. Compute a floor-plane perspective transform with cv2.getPerspectiveTransform.
    3. Warp the box mask into the metric floor plane to measure L and W in cm.
    4. Estimate H from the visible vertical extent of the box in the image scaled
       by the reference sheet's local pixel-per-cm ratio.
    """
    if ref_corners is None:
        ref_corners = find_reference_sheet(image_bgr, exclude_mask=mask)
    if ref_corners is None:
        raise ValueError(
            "Could not detect the 8.5 x 11 in reference sheet in the image. "
            "Ensure a white letter-size sheet is flat on the floor and clearly visible."
        )

    ordered = _order_quad_corners(ref_corners)
    top_edge_px = float(np.linalg.norm(ordered[1] - ordered[0]))
    left_edge_px = float(np.linalg.norm(ordered[3] - ordered[0]))

    # Match longer detected paper edge to 11 in (27.94 cm) and shorter to 8.5 in (21.59 cm)
    if top_edge_px >= left_edge_px:
        ref_w_cm, ref_h_cm = LETTER_LENGTH_CM, LETTER_WIDTH_CM
    else:
        ref_w_cm, ref_h_cm = LETTER_WIDTH_CM, LETTER_LENGTH_CM

    dst_w = ref_w_cm * px_per_cm_target
    dst_h = ref_h_cm * px_per_cm_target
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [dst_w, 0.0],
            [dst_w, dst_h],
            [0.0, dst_h],
        ],
        dtype=np.float32,
    )

    h_base = cv2.getPerspectiveTransform(ordered, dst_pts)

    orig_ys, orig_xs = np.where(mask)
    if len(orig_xs) < 10:
        raise ValueError("Box mask is empty.")
    x1, y1, x2, y2 = int(orig_xs.min()), int(orig_ys.min()), int(orig_xs.max()), int(orig_ys.max())

    # Project the lower silhouette boundary (z = 0 floor contact) into the rectified floor plane
    floor_pts = []
    for x in range(x1, x2 + 1):
        col_ys = np.where(mask[:, x])[0]
        if len(col_ys) > 0:
            floor_pts.append([float(x), float(col_ys.max())])

    if len(floor_pts) < 10:
        raise ValueError("Not enough floor-contact points in box mask.")

    floor_arr = np.array([floor_pts], dtype=np.float32)
    warped_floor = cv2.perspectiveTransform(floor_arr, h_base)[0] / px_per_cm_target

    # Split the floor-contact polyline at its sharpest corner (e.g. fbr between fbl and bbr)
    # so we measure the two base edges directly instead of fitting a rotated minAreaRect
    # across the L-shaped diagonal.
    p_start, p_end = warped_floor[0], warped_floor[-1]
    chord = p_end - p_start
    chord_len = float(np.linalg.norm(chord))
    if chord_len > 1e-6:
        perp_dists = np.abs(
            chord[0] * (warped_floor[:, 1] - p_start[1])
            - chord[1] * (warped_floor[:, 0] - p_start[0])
        ) / chord_len
        corner_idx = int(np.argmax(perp_dists))
        max_perp_cm = float(perp_dists[corner_idx])
    else:
        corner_idx = 0
        max_perp_cm = 0.0

    if max_perp_cm > 2.0:
        d1 = float(np.linalg.norm(warped_floor[corner_idx] - p_start))
        d2 = float(np.linalg.norm(p_end - warped_floor[corner_idx]))
        length_cm = max(d1, d2)
        width_cm = min(d1, d2)
    else:
        rect = cv2.minAreaRect(warped_floor.astype(np.float32))
        (_, _), (rw_cm, rh_cm), _ = rect
        length_cm = max(float(rw_cm), float(rh_cm))
        width_cm = min(float(rw_cm), float(rh_cm))

    # Estimate height from the front vertical face (columns near the lowest y_bottom),
    # using the 5th percentile of column heights so the elevated back-top edge does not inflate H.
    local_px_per_cm = max(top_edge_px, left_edge_px) / LETTER_LENGTH_CM
    bottom_ys = np.array([pt[1] for pt in floor_pts])
    front_thresh = bottom_ys.max() - 0.05 * max(1, y2 - y1)
    front_cols = [(x, yb) for (x, yb) in floor_pts if yb >= front_thresh]
    if len(front_cols) > 10:
        front_cols = front_cols[3:-3]
    front_heights_px = []
    for x, yb in front_cols:
        col_ys = np.where(mask[:, int(x)])[0]
        front_heights_px.append(float(yb - col_ys.min()))

    box_pixel_height = float(np.percentile(front_heights_px, 5)) if front_heights_px else float(y2 - y1) * 0.65
    height_cm = max(1.0, box_pixel_height / max(local_px_per_cm, 1e-6))

    l_in = length_cm / CM_PER_INCH
    w_in = width_cm / CM_PER_INCH
    h_in = height_cm / CM_PER_INCH
    dw = dim_weight(length_cm, width_cm, height_cm)

    return BoxMeasurement(
        length_cm=round(length_cm, 2),
        width_cm=round(width_cm, 2),
        height_cm=round(height_cm, 2),
        length_in=round(l_in, 2),
        width_in=round(w_in, 2),
        height_in=round(h_in, 2),
        dim_weight_lb=round(dw, 2),
        px_per_cm=round(local_px_per_cm, 2),
        mask=mask,
        bbox_xyxy=(x1, y1, x2, y2),
        ref_corners=ordered,
        segmentation_method=segmentation_method,
    )


def measure_box_moge(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    model_id: str = "Ruicheng/moge-vitl",
) -> BoxMeasurement:
    """Approach 2 (optional): Monocular metric depth with Microsoft MoGe + Open3D OBB.

    MoGe outputs metric depth in real meters (unlike MiDaS or Depth Anything V2,
    which output relative depth only). Requires `open3d` and `moge` installed.
    """
    try:
        import open3d as o3d
        import torch
        from moge.model.v1 import MoGeModel
    except ImportError as exc:
        raise ImportError(
            "Approach 2 requires `open3d` and `moge`. Install with: "
            "pip install open3d git+https://github.com/microsoft/MoGe.git"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    moge_model = MoGeModel.from_pretrained(model_id).to(device).eval()

    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = torch.tensor(img_rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)

    with torch.no_grad():
        output = moge_model.infer(img_tensor)

    points_m = output["points"].cpu().numpy()  # (H, W, 3) in meters
    valid_mask = mask.astype(bool) & np.isfinite(points_m).all(axis=-1)
    pts = points_m[valid_mask]
    if len(pts) < 30:
        raise ValueError("Not enough valid 3D points inside the box mask for OBB fitting.")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    obb = pcd.get_oriented_bounding_box()
    extents_cm = sorted([float(e) * 100.0 for e in obb.extent], reverse=True)
    length_cm, width_cm, height_cm = extents_cm[0], extents_cm[1], extents_cm[2]

    ys, xs = np.where(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    dw = dim_weight(length_cm, width_cm, height_cm)

    return BoxMeasurement(
        length_cm=round(length_cm, 2),
        width_cm=round(width_cm, 2),
        height_cm=round(height_cm, 2),
        length_in=round(length_cm / CM_PER_INCH, 2),
        width_in=round(width_cm / CM_PER_INCH, 2),
        height_in=round(height_cm / CM_PER_INCH, 2),
        dim_weight_lb=round(dw, 2),
        px_per_cm=0.0,
        mask=mask,
        bbox_xyxy=bbox,
        ref_corners=None,
        segmentation_method="moge+open3d",
    )


def evaluate_dimensioner_csv(
    gt_csv: str | Any,
    images_dir: str | Any,
    out_csv: str | Any,
) -> Any:
    """Evaluate Approach 1 dimensioner against a ground-truth CSV and write errors CSV.

    CSV columns expected: image, true_length_cm, true_width_cm, true_height_cm.
    If no valid reference sheet is detected, measurement_status is set to
    'no_valid_reference' and predicted dimensions are left blank.
    """
    from pathlib import Path
    import pandas as pd

    gt_path = Path(gt_csv)
    img_dir = Path(images_dir)
    out_path = Path(out_csv)

    if not gt_path.exists():
        return None

    gt_df = pd.read_csv(gt_path)
    rows: list[dict[str, Any]] = []

    for _, row in gt_df.iterrows():
        img_path = img_dir / str(row["image"])
        if not img_path.exists():
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        dets = segment_box(img_bgr)
        if not dets:
            rows.append(
                {
                    "image": row["image"],
                    "measurement_status": "no_box_detected",
                    "true_L_cm": float(row["true_length_cm"]),
                    "pred_L_cm": "",
                    "err_L_cm": "",
                    "true_W_cm": float(row["true_width_cm"]),
                    "pred_W_cm": "",
                    "err_W_cm": "",
                    "true_H_cm": float(row["true_height_cm"]),
                    "pred_H_cm": "",
                    "err_H_cm": "",
                    "max_dim_err_cm": "",
                }
            )
            continue

        ref_corners = find_reference_sheet(img_bgr, exclude_mask=dets[0]["mask"])
        if ref_corners is None:
            rows.append(
                {
                    "image": row["image"],
                    "measurement_status": "no_valid_reference",
                    "true_L_cm": float(row["true_length_cm"]),
                    "pred_L_cm": "",
                    "err_L_cm": "",
                    "true_W_cm": float(row["true_width_cm"]),
                    "pred_W_cm": "",
                    "err_W_cm": "",
                    "true_H_cm": float(row["true_height_cm"]),
                    "pred_H_cm": "",
                    "err_H_cm": "",
                    "max_dim_err_cm": "",
                }
            )
            continue

        pred = measure_box(
            img_bgr,
            dets[0]["mask"],
            ref_corners=ref_corners,
            segmentation_method=dets[0]["method"],
        )
        err_l = abs(pred.length_cm - float(row["true_length_cm"]))
        err_w = abs(pred.width_cm - float(row["true_width_cm"]))
        err_h = abs(pred.height_cm - float(row["true_height_cm"]))
        rows.append(
            {
                "image": row["image"],
                "measurement_status": "ok",
                "true_L_cm": float(row["true_length_cm"]),
                "pred_L_cm": pred.length_cm,
                "err_L_cm": round(err_l, 2),
                "true_W_cm": float(row["true_width_cm"]),
                "pred_W_cm": pred.width_cm,
                "err_W_cm": round(err_w, 2),
                "true_H_cm": float(row["true_height_cm"]),
                "pred_H_cm": pred.height_cm,
                "err_H_cm": round(err_h, 2),
                "max_dim_err_cm": round(max(err_l, err_w, err_h), 2),
            }
        )

    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df

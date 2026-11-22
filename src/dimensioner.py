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
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = float(h * w)
    candidates = [
        c for c in contours
        if 0.02 * img_area < cv2.contourArea(c) < 0.85 * img_area
    ]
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
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(4)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def find_reference_sheet(
    image_bgr: np.ndarray,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Detect a white US letter-size reference sheet (8.5 x 11 in) on the floor.

    Returns 4 ordered corner points (4, 2) float32 or None if not found.
    """
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # White paper: low saturation, high value
    white_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 65, 255]))
    if exclude_mask is not None:
        white_mask[exclude_mask.astype(bool)] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.005 * img_area or area > 0.35 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = _order_quad_corners(approx)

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
    margin = 400.0
    dst_pts = np.array(
        [
            [margin, margin],
            [margin + dst_w, margin],
            [margin + dst_w, margin + dst_h],
            [margin, margin + dst_h],
        ],
        dtype=np.float32,
    )

    h_mat = cv2.getPerspectiveTransform(ordered, dst_pts)

    # Warp box mask into the rectified floor plane
    img_h, img_w = image_bgr.shape[:2]
    out_w = int(dst_w + 2 * margin + img_w)
    out_h = int(dst_h + 2 * margin + img_h)
    # Keep warped canvas bounded
    out_w = min(max(out_w, 1200), 4000)
    out_h = min(max(out_h, 1200), 4000)

    mask_u8 = (mask.astype(np.uint8)) * 255
    warped_mask = cv2.warpPerspective(mask_u8, h_mat, (out_w, out_h), flags=cv2.INTER_NEAREST)

    ys, xs = np.where(warped_mask > 127)
    if len(xs) < 10:
        raise ValueError("Box mask fell outside the warped floor-plane canvas.")

    pts_warped = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts_warped)
    (_, _), (rw_px, rh_px), _ = rect
    dim1_cm = float(rw_px) / px_per_cm_target
    dim2_cm = float(rh_px) / px_per_cm_target
    length_cm = max(dim1_cm, dim2_cm)
    width_cm = min(dim1_cm, dim2_cm)

    # Estimate height from visible vertical face using local px/cm scale from reference sheet
    local_px_per_cm = 0.5 * ((top_edge_px / ref_w_cm) + (left_edge_px / ref_h_cm))
    orig_ys, orig_xs = np.where(mask)
    x1, y1, x2, y2 = int(orig_xs.min()), int(orig_ys.min()), int(orig_xs.max()), int(orig_ys.max())
    box_pixel_height = float(y2 - y1)
    # Approximate vertical projection by subtracting foreshortened top footprint if tilted
    height_cm = max(1.0, (box_pixel_height * 0.65) / max(local_px_per_cm, 1e-6))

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

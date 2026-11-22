"""Gaze and pose association for identifying which box a worker scanned."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


def _cosine_alignment(origin: tuple[float, float], direction: tuple[float, float], target: tuple[float, float]) -> float:
    """Compute clamped cosine similarity in [0, 1] between a ray and a target point."""
    vx = target[0] - origin[0]
    vy = target[1] - origin[1]
    norm_v = math.hypot(vx, vy)
    norm_d = math.hypot(direction[0], direction[1])
    if norm_v < 1e-6 or norm_d < 1e-6:
        return 0.0
    cos_sim = (vx * direction[0] + vy * direction[1]) / (norm_v * norm_d)
    return max(0.0, float(cos_sim))


def score_boxes(
    boxes: list[tuple[int, int, int, int]],
    frame_shape: tuple[int, int],
    wrists: list[tuple[float, float]] | None = None,
    head_pose: dict[str, Any] | None = None,
    body_facing: dict[str, Any] | None = None,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> tuple[list[float], list[dict[str, float]]]:
    """Score each candidate box using a weighted sum of hand, head, and body cues.

    Args:
        boxes: List of (x1, y1, x2, y2) bounding boxes in pixel coordinates.
        frame_shape: (height, width) of the video frame.
        wrists: List of (x, y) pixel coordinates for detected wrists.
        head_pose: {"origin": (x, y), "direction": (dx, dy), "yaw": float, "pitch": float}.
        body_facing: {"origin": (x, y), "direction": (dx, dy)}.
        weights: (w_hand, w_head, w_body).

    Returns:
        (scores, per_box_cues)
    """
    h, w = frame_shape[:2]
    diag = math.hypot(w, h) or 1.0
    w_hand, w_head, w_body = weights

    scores: list[float] = []
    cues_list: list[dict[str, float]] = []

    for x1, y1, x2, y2 in boxes:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # 1. Hand proximity cue
        if wrists:
            min_dist = min(math.hypot(cx - wx, cy - wy) for wx, wy in wrists)
            s_hand = math.exp(-3.0 * min_dist / diag)
        else:
            s_hand = 0.0

        # 2. Head orientation cue (proxy for gaze; 0.0 if face is occluded)
        if head_pose is not None:
            s_head = _cosine_alignment(head_pose["origin"], head_pose["direction"], (cx, cy))
        else:
            s_head = 0.0

        # 3. Body orientation cue
        if body_facing is not None:
            s_body = _cosine_alignment(body_facing["origin"], body_facing["direction"], (cx, cy))
        else:
            s_body = 0.0

        total = w_hand * s_hand + w_head * s_head + w_body * s_body
        scores.append(round(float(total), 4))
        cues_list.append(
            {
                "hand": round(float(s_hand), 4),
                "head": round(float(s_head), 4),
                "body": round(float(s_body), 4),
            }
        )

    return scores, cues_list


def predict_target(
    boxes: list[tuple[int, int, int, int]],
    frame_shape: tuple[int, int],
    wrists: list[tuple[float, float]] | None = None,
    head_pose: dict[str, Any] | None = None,
    body_facing: dict[str, Any] | None = None,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> dict[str, Any]:
    """Predict the scanned target box and confidence (margin between top two boxes)."""
    if not boxes:
        return {"target_box": -1, "confidence": 0.0, "scores": [], "cues": []}

    scores, cues = score_boxes(boxes, frame_shape, wrists, head_pose, body_facing, weights)
    ranked = sorted(enumerate(scores), key=lambda kv: kv[1], reverse=True)
    best_idx, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = round(float(best_score - second_score), 4)

    return {
        "target_box": int(best_idx),
        "confidence": confidence,
        "scores": scores,
        "cues": cues,
    }


def extract_pose_and_head(frame_bgr: np.ndarray) -> dict[str, Any]:
    """Extract wrists, body facing, and head pose (yaw/pitch proxy) using MediaPipe.

    Supports classic `mediapipe.solutions` (used on ICRN) and gracefully handles
    environments where `mediapipe.solutions` is unavailable (e.g., MediaPipe 1.x
    on macOS without downloaded task bundles).
    """
    h, w = frame_bgr.shape[:2]
    wrists: list[tuple[float, float]] = []
    head_pose: dict[str, Any] | None = None
    body_facing: dict[str, Any] | None = None

    try:
        import mediapipe as mp
    except ImportError:
        return {"wrists": wrists, "head_pose": head_pose, "body_facing": body_facing, "backend": "unavailable"}

    if not hasattr(mp, "solutions"):
        return {
            "wrists": wrists,
            "head_pose": head_pose,
            "body_facing": body_facing,
            "backend": f"mediapipe_{getattr(mp, '__version__', 'unknown')}_no_solutions",
        }

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Pose: shoulders + wrists
    with mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.4) as pose:
        pose_res = pose.process(rgb)
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks.landmark
            # Left wrist (15), Right wrist (16)
            for idx in (15, 16):
                if lm[idx].visibility > 0.3:
                    wrists.append((lm[idx].x * w, lm[idx].y * h))

            # Left shoulder (11), Right shoulder (12), Nose (0)
            ls, rs, nose = lm[11], lm[12], lm[0]
            mid_x = 0.5 * (ls.x + rs.x) * w
            mid_y = 0.5 * (ls.y + rs.y) * h
            # Torso facing direction approximated by shoulder-midpoint-to-nose vector
            dx = (nose.x * w) - mid_x
            dy = (nose.y * h) - mid_y
            body_facing = {"origin": (mid_x, mid_y), "direction": (dx, dy)}

    # Face Mesh: head pose yaw/pitch proxy
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as fm:
        face_res = fm.process(rgb)
        if face_res.multi_face_landmarks:
            flm = face_res.multi_face_landmarks[0].landmark
            nose_tip = flm[1]
            left_cheek = flm[234]
            right_cheek = flm[454]
            forehead = flm[10]
            chin = flm[152]

            cx = 0.5 * (left_cheek.x + right_cheek.x)
            cy = 0.5 * (forehead.y + chin.y)
            yaw = (nose_tip.x - cx) * 3.0
            pitch = (nose_tip.y - cy) * 3.0
            head_pose = {
                "origin": (nose_tip.x * w, nose_tip.y * h),
                "direction": (math.sin(yaw), math.sin(pitch) + 0.15),
                "yaw": round(float(math.degrees(yaw)), 2),
                "pitch": round(float(math.degrees(pitch)), 2),
            }

    return {
        "wrists": wrists,
        "head_pose": head_pose,
        "body_facing": body_facing,
        "backend": "mediapipe_solutions",
    }


def detect_boxes_yolo(frame_bgr: np.ndarray, model: Any | None = None, conf: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Detect candidate boxes in a frame using YOLO, sorted left-to-right."""
    if model is None:
        from ultralytics import YOLO

        model = YOLO("yolo11n.pt")

    results = model.predict(frame_bgr, conf=conf, verbose=False)
    boxes: list[tuple[int, int, int, int]] = []
    if results and results[0].boxes is not None:
        for i in range(len(results[0].boxes)):
            cls_id = int(results[0].boxes.cls[i].item())
            if cls_id == 0:  # skip person
                continue
            x1, y1, x2, y2 = [int(v) for v in results[0].boxes.xyxy[i].cpu().numpy()]
            boxes.append((x1, y1, x2, y2))

    boxes.sort(key=lambda b: 0.5 * (b[0] + b[2]))
    return boxes


def evaluate_trials(
    trials_df: pd.DataFrame,
    trials_dir: str | Path,
    yolo_model: Any | None = None,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate gaze/pose association across all trials in trials_df."""
    trials_dir = Path(trials_dir)
    records: list[dict[str, Any]] = []

    for _, row in trials_df.iterrows():
        clip_path = trials_dir / str(row["clip"])
        if not clip_path.exists():
            continue

        cap = cv2.VideoCapture(str(clip_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = int(float(row["scan_timestamp"]) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            continue

        boxes = detect_boxes_yolo(frame, model=yolo_model)
        cues_info = extract_pose_and_head(frame)
        pred = predict_target(
            boxes=boxes,
            frame_shape=frame.shape[:2],
            wrists=cues_info["wrists"],
            head_pose=cues_info["head_pose"],
            body_facing=cues_info["body_facing"],
            weights=weights,
        )
        true_idx = int(row["true_target_box"])
        is_easy = str(row.get("easy", "true")).strip().lower() in {"true", "1", "yes"}
        records.append(
            {
                "clip": row["clip"],
                "true_target_box": true_idx,
                "pred_target_box": pred["target_box"],
                "confidence": pred["confidence"],
                "correct": int(pred["target_box"] == true_idx),
                "easy": is_easy,
            }
        )

    res_df = pd.DataFrame(records)
    if res_df.empty:
        return res_df, {"overall_acc": 0.0, "easy_acc": 0.0, "hard_acc": 0.0, "n_trials": 0}

    easy_df = res_df[res_df["easy"]]
    hard_df = res_df[~res_df["easy"]]
    summary = {
        "overall_acc": round(float(res_df["correct"].mean()), 4),
        "easy_acc": round(float(easy_df["correct"].mean()), 4) if not easy_df.empty else float("nan"),
        "hard_acc": round(float(hard_df["correct"].mean()), 4) if not hard_df.empty else float("nan"),
        "n_trials": int(len(res_df)),
    }
    return res_df, summary

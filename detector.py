"""RSO detection inference (custom ONNX YOLO model or OpenCV baseline) and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import tempfile

import cv2
import numpy as np

from image_generator import RSOStreakTruth


@dataclass
class DetectionPrediction:
    """Predicted RSO bounding box and confidence/SNR score."""

    bbox_xywh: list[float]  # [x, y, w, h] in image pixels
    centroid_px: tuple[float, float]
    score: float
    elongation: float
    label: str


@dataclass
class BenchmarkMetrics:
    """Detection evaluation metrics against synthetic ground truth."""

    true_positives: int
    false_positives: int
    false_negatives: int
    best_iou: float
    centroid_error_px: float | None


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union for [x, y, w, h] bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-9, aw * ah + bw * bh - inter)
    return float(inter / union)


def detect_rso_opencv_baseline(
    raw_adu: np.ndarray,
    psf_sigma_px: float,
    sigma_thresh: float = 5.0,
    min_area_px: int = 8,
    min_elongation: float = 1.6,
) -> list[DetectionPrediction]:
    """Matched-filter + MAD-threshold RSO streak detector using OpenCV & NumPy."""
    img = raw_adu.astype(np.float32)

    # Robust sky background estimation (Median + MAD)
    med = float(np.median(img))
    mad = float(np.median(np.abs(img - med)))
    bg_std = max(1e-3, 1.4826 * mad)
    sub = img - med

    # Matched Gaussian filter to boost faint streak SNR
    k_sigma = max(0.8, float(psf_sigma_px))
    filtered = cv2.GaussianBlur(sub, (0, 0), sigmaX=k_sigma, sigmaY=k_sigma)
    f_med = float(np.median(filtered))
    f_mad = float(np.median(np.abs(filtered - f_med)))
    f_std = max(1e-3, 1.4826 * f_mad)

    binary = ((filtered - f_med) > (sigma_thresh * f_std)).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    preds: list[DetectionPrediction] = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        if area < min_area_px:
            continue

        ys, xs = np.where(labels == lbl)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        rw, rh = rect[1]
        major = max(rw, rh)
        minor = max(1.0, min(rw, rh))
        elongation = float(major / minor)

        if elongation < min_elongation:
            continue

        peak_snr = float(np.max(sub[ys, xs]) / bg_std)
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        preds.append(
            DetectionPrediction(
                bbox_xywh=[float(x), float(y), float(w), float(h)],
                centroid_px=(cx, cy),
                score=peak_snr,
                elongation=elongation,
                label="RSO_streak (CV)",
            )
        )

    preds.sort(key=lambda p: p.score, reverse=True)
    return preds


def load_onnx_net(model_bytes: bytes) -> cv2.dnn.Net:
    """Load an ONNX model from uploaded bytes via OpenCV DNN."""
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
        tmp.write(model_bytes)
        tmp_path = tmp.name
    try:
        net = cv2.dnn.readNetFromONNX(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return net


def detect_rso_onnx_yolo(
    net: cv2.dnn.Net,
    image_u8: np.ndarray,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    input_size: int = 640,
) -> list[DetectionPrediction]:
    """Run YOLO ONNX inference on a synthetic frame using OpenCV DNN."""
    img_bgr = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2BGR) if image_u8.ndim == 2 else image_u8
    h, w = img_bgr.shape[:2]

    blob = cv2.dnn.blobFromImage(
        img_bgr, scalefactor=1.0 / 255.0, size=(input_size, input_size), swapRB=True, crop=False
    )
    net.setInput(blob)
    out = np.squeeze(net.forward())

    # Handle YOLOv8 (4+C, N) vs YOLOv5 (N, 5+C) shapes
    if out.ndim != 2:
        return []
    is_v8 = out.shape[0] < out.shape[1]
    if is_v8:
        out = out.T  # (N, 4+C)

    boxes: list[list[int]] = []
    scores: list[float] = []
    sx, sy = w / float(input_size), h / float(input_size)

    for row in out:
        if is_v8:
            cls_scores = row[4:]
            conf = float(np.max(cls_scores))
        else:
            obj_conf = float(row[4])
            cls_scores = row[5:]
            conf = obj_conf * float(np.max(cls_scores)) if len(cls_scores) else obj_conf

        if conf < conf_thresh:
            continue

        cx, cy, bw, bh = row[0] * sx, row[1] * sy, row[2] * sx, row[3] * sy
        x1 = int(round(cx - 0.5 * bw))
        y1 = int(round(cy - 0.5 * bh))
        boxes.append([x1, y1, int(round(bw)), int(round(bh))])
        scores.append(conf)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, nms_thresh)
    preds: list[DetectionPrediction] = []
    for idx in np.array(indices).flatten():
        x, y, bw, bh = boxes[idx]
        preds.append(
            DetectionPrediction(
                bbox_xywh=[float(x), float(y), float(bw), float(bh)],
                centroid_px=(x + 0.5 * bw, y + 0.5 * bh),
                score=scores[idx],
                elongation=max(bw, bh) / max(1.0, min(bw, bh)),
                label="RSO (ONNX)",
            )
        )
    return preds


def evaluate_predictions(
    preds: list[DetectionPrediction],
    truths: list[RSOStreakTruth],
    iou_thresh: float = 0.25,
) -> BenchmarkMetrics:
    """Match predicted boxes against ground-truth RSO streaks."""
    gt_in_fov = [t for t in truths if t.in_fov]
    matched_preds: set[int] = set()
    tp = 0
    best_iou = 0.0
    centroid_err: float | None = None

    for gt in gt_in_fov:
        top_iou = 0.0
        top_idx = -1
        for i, p in enumerate(preds):
            if i in matched_preds:
                continue
            iou = compute_iou(p.bbox_xywh, gt.bbox_coco)
            if iou > top_iou:
                top_iou = iou
                top_idx = i

        best_iou = max(best_iou, top_iou)
        if top_idx >= 0 and top_iou >= iou_thresh:
            tp += 1
            matched_preds.add(top_idx)
            px, py = preds[top_idx].centroid_px
            centroid_err = math.hypot(px - gt.x_center_px, py - gt.y_center_px)

    fp = len(preds) - tp
    fn = len(gt_in_fov) - tp
    return BenchmarkMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        best_iou=best_iou,
        centroid_error_px=centroid_err,
    )


def draw_predictions_overlay(
    annotated_bgr: np.ndarray,
    preds: list[DetectionPrediction],
) -> np.ndarray:
    """Draw predicted bounding boxes in orange on top of an image."""
    vis = annotated_bgr.copy()
    for p in preds:
        x, y, w, h = [int(round(v)) for v in p.bbox_xywh]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 165, 255), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            vis,
            f"{p.label} {p.score:.2f}",
            (x, min(vis.shape[0] - 6, y + h + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    return vis
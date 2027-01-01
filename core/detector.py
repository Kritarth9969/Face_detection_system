"""SCRFD face detector wrapper (InsightFace + ONNX Runtime).

The output format is the same for every model:
  boxes: Nx5  -> [x1, y1, x2, y2, score]
  kpss:  Nx5x2 -> 5 landmarks (x, y)
"""
import os

import numpy as np
from insightface.model_zoo.scrfd import SCRFD

import config


class FaceDetector:
    def __init__(self, model_path, input_size, det_thresh, nms_thresh=config.NMS_THRESH,
                 ctx_id=config.CTX_ID):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Detector model not found: {model_path}\n"
                "Run `python download_models.py` or place the .onnx file in models/."
            )
        size = (int(input_size), int(input_size))
        self.model_name = os.path.basename(model_path)
        self.det = SCRFD(model_path)
        self.det.prepare(ctx_id, input_size=size, det_thresh=det_thresh, nms_thresh=nms_thresh)

    def detect(self, bgr_frame):
        """Returns (boxes Nx5, kpss Nx5x2). Returns empty arrays when no face is found."""
        boxes, kpss = self.det.detect(bgr_frame, max_num=0, metric="default")
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)
        return boxes, kpss

    def detect_tiled(self, bgr_frame, grid=(2, 2), overlap=0.2):
        return detect_tiled(self, bgr_frame, grid, overlap)


def _nms(boxes, kpss, thresh):
    """Greedy NMS. The higher score (boxes[:,4]) wins."""
    if len(boxes) == 0:
        return boxes, kpss
    order = np.argsort(-boxes[:, 4])
    keep = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= thresh]
    keep = np.asarray(keep, dtype=np.int64)
    return boxes[keep], kpss[keep]


def detect_tiled(detector, bgr_frame, grid=(2, 2), overlap=0.2):
    """Full frame + overlapping tiles. Distant small faces appear larger in tiles and are detected.

    grid=(1,1) processes only the full frame. Tile boxes/kps are converted back to frame coordinates.
    """
    cols, rows = int(grid[0]), int(grid[1])
    boxes, kpss = detector.detect(bgr_frame)
    if cols * rows <= 1:
        return boxes, kpss

    H, W = bgr_frame.shape[:2]
    tw = min(W, int(W / cols * (1 + overlap)))
    th = min(H, int(H / rows * (1 + overlap)))
    all_b = [boxes]
    all_k = [kpss]
    for r in range(rows):
        for c in range(cols):
            x0 = int(round((W - tw) * c / (cols - 1))) if cols > 1 else 0
            y0 = int(round((H - th) * r / (rows - 1))) if rows > 1 else 0
            tile = bgr_frame[y0:y0 + th, x0:x0 + tw]
            tb, tk = detector.detect(tile)
            if len(tb):
                tb = tb.copy(); tk = tk.copy()
                tb[:, [0, 2]] += x0
                tb[:, [1, 3]] += y0
                tk[:, :, 0] += x0
                tk[:, :, 1] += y0
                all_b.append(tb); all_k.append(tk)
    boxes = np.concatenate(all_b).astype(np.float32)
    kpss = np.concatenate(all_k).astype(np.float32)
    return _nms(boxes, kpss, config.NMS_THRESH)

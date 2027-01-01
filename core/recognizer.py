"""EdgeFace XXS recognizer: aligns a face and returns a normalized 512-dim embedding.

For stability, run the same model on the original and horizontally flipped crop,
then average both embeddings. No additional model is used.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

import config

# ArcFace standard 5-point template (112x112)
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def align_face(bgr_frame, kps):
    """Create a 112x112 aligned crop from 5 landmarks."""
    kps = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST)
    if M is None:
        raise ValueError("Face alignment failed: landmarks invalid")
    return cv2.warpAffine(bgr_frame, M, (112, 112), borderValue=0.0)


def _unit(v):
    n = np.linalg.norm(v)
    if n < 1e-10:
        raise ValueError("Invalid embedding: zero norm")
    return v / n


def _prep(aligned_bgr):
    img = cv2.cvtColor(np.ascontiguousarray(aligned_bgr), cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - 127.5) / 127.5
    return np.transpose(img, (2, 0, 1))[None]


class Recognizer:
    def __init__(self, model_path=config.RECOGNITION_MODEL, threads=config.RECOG_THREADS):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Recognition model not found: {model_path}\n"
                "Place edgeface_xxs.onnx in the models/ folder."
            )
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _forward(self, aligned_bgr):
        out = self.session.run(None, {self.input_name: _prep(aligned_bgr)})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def embed_aligned(self, aligned_bgr, tta=config.USE_FLIP_TTA):
        """Create a unit embedding from an aligned 112x112 crop."""
        e = _unit(self._forward(aligned_bgr))
        if tta:
            f = _unit(self._forward(np.ascontiguousarray(aligned_bgr[:, ::-1])))
            e = _unit(e + f)
        return e

    def embed(self, bgr_frame, kps):
        return self.embed_aligned(align_face(bgr_frame, kps))

"""Face detection and ArcFace embeddings via insightface (buffalo_l pack).

buffalo_l bundles SCRFD (detection + 5 landmarks) and ArcFace ResNet-50
(recognition). Weights download on first use into `model_root`.
Note: insightface's pretrained models are licensed for non-commercial
research use only.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class DetectedFace:
    bbox: tuple  # (x1, y1, x2, y2) in image pixels
    det_score: float
    kps: np.ndarray  # 5 keypoints (x, y): left eye, right eye, nose, mouth left, mouth right
    embedding: np.ndarray | None  # L2-normalised ArcFace embedding (512,); None if detection-only


class FaceAnalyzer:
    def __init__(self, model_root, det_size=(640, 640), recognition=True):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name="buffalo_l",
            root=str(model_root),
            allowed_modules=["detection", "recognition"] if recognition else ["detection"],
        )
        self.app.prepare(ctx_id=-1, det_size=det_size)  # ctx_id=-1: CPU

    def detect(self, img):
        """Return all faces in a PIL RGB image, largest first."""
        bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])  # insightface expects OpenCV BGR
        faces = self.app.get(bgr)
        if not faces:
            # SCRFD misses faces that fill most of the frame (close-ups, tightly
            # cropped datasets). Retry with a black border, then shift back.
            pad = max(bgr.shape[:2]) // 2
            faces = self.app.get(np.pad(bgr, ((pad, pad), (pad, pad), (0, 0))))
            for f in faces:
                f.bbox = f.bbox - pad
                f.kps = f.kps - pad
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return [
            DetectedFace(
                bbox=tuple(float(v) for v in f.bbox),
                det_score=float(f.det_score),
                kps=np.asarray(f.kps, dtype=float),
                # normed_embedding is a property; absent in detection-only mode
                embedding=f.normed_embedding if f.get("embedding") is not None else None,
            )
            for f in faces
        ]

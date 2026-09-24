"""The three checks. Each returns {"score": float | None, "cam": PIL.Image | None}.

A score of None means the model is not available; the decision engine then
refers the case to manual review instead of guessing.
"""

import numpy as np


class LivenessModel:
    """Stage 1: presentation-attack detection (print / replay / mask).

    TODO: lightweight CNN (e.g. MobileNetV3) trained on CelebA-Spoof and
    OULU-NPU. Output P(live). Evaluate with APCER/BPCER (ISO/IEC 30107-3).
    """

    def __init__(self, weights_path=None):
        self.model = None  # load torch weights from weights_path here

    def predict(self, face):
        if self.model is None or face is None:
            return {"score": None, "cam": None}
        raise NotImplementedError


class DeepfakeModel:
    """Stage 2: face-swap / AI-generated face detection.

    TODO: pretrained CNN backbone (e.g. EfficientNet / Xception) fine-tuned on
    FaceForensics++ and tested cross-dataset on Celeb-DF. Output P(fake).
    """

    def __init__(self, weights_path=None):
        self.model = None

    def predict(self, face):
        if self.model is None or face is None:
            return {"score": None, "cam": None}
        raise NotImplementedError


class FaceMatcher:
    """Stage 3: selfie vs ID portrait with pretrained ArcFace.

    Takes DetectedFace objects (see faces.py); score = cosine similarity of
    their L2-normalised embeddings, in [-1, 1].
    """

    def compare(self, selfie_face, id_face):
        if selfie_face is None or id_face is None:
            return {"score": None}
        return {"score": float(np.dot(selfie_face.embedding, id_face.embedding))}

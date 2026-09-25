"""The three checks. Each returns {"score": float | None, "cam": PIL.Image | None}.

A score of None means the model is not available; the decision engine then
refers the case to manual review instead of guessing.
"""

import numpy as np


class FaceMatcher:
    """Stage 3: selfie vs ID portrait with pretrained ArcFace.

    Takes DetectedFace objects (see faces.py); score = cosine similarity of
    their L2-normalised embeddings, in [-1, 1].
    """

    def compare(self, selfie_face, id_face):
        if selfie_face is None or id_face is None:
            return {"score": None}
        return {"score": float(np.dot(selfie_face.embedding, id_face.embedding))}

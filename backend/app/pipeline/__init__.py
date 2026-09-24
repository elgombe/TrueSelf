"""The TrueSelf verification pipeline: preprocess -> liveness -> deepfake -> match -> decide."""

from .active_liveness import verify_challenge
from .decision import decide
from .deepfake import DeepfakeModel
from .explain import save_heatmap_overlay
from .faces import FaceAnalyzer
from .models import FaceMatcher, LivenessModel
from .preprocess import crop_face, face_issues, load_image, quality_check

_models = {}


def _get_models(weights_dir):
    if not _models:
        _models["faces"] = FaceAnalyzer(weights_dir / "insightface")
        _models["liveness"] = LivenessModel(weights_dir / "liveness.pt")
        _models["deepfake"] = DeepfakeModel(weights_dir / "deepfake.pt")
        _models["match"] = FaceMatcher()
    return _models


def run_pipeline(
    selfie_path,
    id_path,
    *,
    verification_id,
    thresholds,
    weights_dir,
    heatmap_dir,
    challenge_steps=None,
    frame_paths=(),
):
    """challenge_steps/frame_paths: the head-movement challenge issued for this
    session and one captured frame per step (see active_liveness.py)."""
    models = _get_models(weights_dir)

    selfie = load_image(selfie_path)
    id_img = load_image(id_path)
    quality_issues = quality_check(selfie, "selfie") + quality_check(id_img, "ID document")

    # Largest face in each image. On the ID this is the portrait.
    # TODO: rectify the document first for skewed ID photos (MIDV-2020).
    selfie_faces = models["faces"].detect(selfie)
    id_faces = models["faces"].detect(id_img)
    quality_issues += face_issues(selfie_faces, "selfie") + face_issues(id_faces, "ID document")

    selfie_det = selfie_faces[0] if selfie_faces else None
    id_det = id_faces[0] if id_faces else None
    selfie_crop = crop_face(selfie, selfie_det.bbox) if selfie_det else None

    # Liveness = active head-movement challenge + passive anti-spoofing model.
    # Take the weaker of whichever is available.
    liveness = models["liveness"].predict(selfie_crop)
    liveness_detail = None
    if challenge_steps is not None:
        frames = [load_image(p) for p in frame_paths]
        liveness_detail = verify_challenge(challenge_steps, selfie_det, frames, models["faces"])
        files = [selfie_path.name, *(p.name for p in frame_paths)]
        for step, name in zip(liveness_detail["steps"], files):
            step["file"] = name
    liveness_scores = [s for s in (liveness["score"],) if s is not None]
    if liveness_detail:
        liveness_scores.append(liveness_detail["score"])
    deepfake = models["deepfake"].predict(selfie, selfie_det)
    match = models["match"].compare(selfie_det, id_det)

    heatmaps = {}
    for name, result in (("liveness", liveness), ("deepfake", deepfake)):
        if result.get("cam") is not None:
            filename = f"{verification_id}_{name}.png"
            # Overlay on the exact crop the model saw, so the map lines up.
            base = result["crop"] if result.get("crop") is not None else selfie_crop
            save_heatmap_overlay(base, result["cam"], heatmap_dir / filename)
            heatmaps[name] = filename

    scores = {
        "liveness": min(liveness_scores) if liveness_scores else None,
        "deepfake": deepfake["score"],
        "match": match["score"],
    }
    notes = {"liveness": liveness_detail["messages"]} if liveness_detail else {}
    decision, reasons = decide(scores, thresholds, quality_issues, notes)

    return {
        "scores": scores,
        "quality_issues": quality_issues,
        "decision": decision,
        "reasons": reasons,
        "heatmaps": heatmaps,
        "liveness_detail": liveness_detail,
    }

"""The TrueSelf verification pipeline: preprocess -> liveness -> deepfake -> match -> decide."""

from .decision import decide
from .explain import save_heatmap_overlay
from .faces import FaceAnalyzer
from .models import DeepfakeModel, FaceMatcher, LivenessModel
from .preprocess import crop_face, face_issues, load_image, quality_check

_models = {}


def _get_models(weights_dir):
    if not _models:
        _models["faces"] = FaceAnalyzer(weights_dir / "insightface")
        _models["liveness"] = LivenessModel(weights_dir / "liveness.pt")
        _models["deepfake"] = DeepfakeModel(weights_dir / "deepfake.pt")
        _models["match"] = FaceMatcher()
    return _models


def run_pipeline(selfie_path, id_path, *, verification_id, thresholds, weights_dir, heatmap_dir):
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

    liveness = models["liveness"].predict(selfie_crop)
    deepfake = models["deepfake"].predict(selfie_crop)
    match = models["match"].compare(selfie_det, id_det)

    heatmaps = {}
    for name, result in (("liveness", liveness), ("deepfake", deepfake)):
        if result.get("cam") is not None:
            filename = f"{verification_id}_{name}.png"
            save_heatmap_overlay(selfie_crop, result["cam"], heatmap_dir / filename)
            heatmaps[name] = filename

    scores = {
        "liveness": liveness["score"],
        "deepfake": deepfake["score"],
        "match": match["score"],
    }
    decision, reasons = decide(scores, thresholds, quality_issues)

    return {
        "scores": scores,
        "quality_issues": quality_issues,
        "decision": decision,
        "reasons": reasons,
        "heatmaps": heatmaps,
    }

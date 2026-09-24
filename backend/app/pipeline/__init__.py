"""The TrueSelf verification pipeline: preprocess -> liveness -> deepfake -> match -> decide."""

from .decision import decide
from .explain import save_heatmap_overlay
from .models import DeepfakeModel, FaceMatcher, LivenessModel
from .preprocess import detect_face, extract_id_portrait, load_image, quality_check

_models = {}


def _get_models(weights_dir):
    if not _models:
        _models["liveness"] = LivenessModel(weights_dir / "liveness.pt")
        _models["deepfake"] = DeepfakeModel(weights_dir / "deepfake.pt")
        _models["match"] = FaceMatcher()
    return _models


def run_pipeline(selfie_path, id_path, *, verification_id, thresholds, weights_dir, heatmap_dir):
    models = _get_models(weights_dir)

    selfie = load_image(selfie_path)
    id_img = load_image(id_path)
    quality_issues = quality_check(selfie, "selfie") + quality_check(id_img, "ID document")

    selfie_face = detect_face(selfie)
    id_face = extract_id_portrait(id_img)

    liveness = models["liveness"].predict(selfie_face)
    deepfake = models["deepfake"].predict(selfie_face)
    match = models["match"].compare(selfie_face, id_face)

    heatmaps = {}
    for name, result in (("liveness", liveness), ("deepfake", deepfake)):
        if result.get("cam") is not None:
            filename = f"{verification_id}_{name}.png"
            save_heatmap_overlay(selfie_face, result["cam"], heatmap_dir / filename)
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

import uuid
from datetime import datetime, timezone

from flask import Blueprint, abort, current_app, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from .models import Verification, db
from .pipeline import run_pipeline

api = Blueprint("api", __name__)

ALLOWED_KINDS = {"uploads", "heatmaps"}


def _save_upload(file_storage, vid, label):
    """Validate that the upload is an image and store it as JPEG."""
    try:
        img = Image.open(file_storage.stream)
        img.verify()
        file_storage.stream.seek(0)
        img = Image.open(file_storage.stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        abort(400, description=f"'{label}' is not a valid image.")
    filename = f"{vid}_{label}.jpg"
    img.save(current_app.config["STORAGE_DIR"] / "uploads" / filename, "JPEG", quality=95)
    return filename


@api.errorhandler(400)
@api.errorhandler(404)
def _json_error(err):
    return jsonify(error=err.description), err.code


@api.get("/health")
def health():
    return {"status": "ok"}


@api.get("/settings")
def settings():
    return {"thresholds": current_app.config["THRESHOLDS"]}


@api.post("/verify")
def verify():
    """Customer submits a selfie and an ID document image."""
    selfie = request.files.get("selfie")
    id_doc = request.files.get("id_document")
    if not selfie or not id_doc:
        abort(400, description="Both 'selfie' and 'id_document' files are required.")

    vid = str(uuid.uuid4())
    selfie_file = _save_upload(selfie, vid, "selfie")
    id_file = _save_upload(id_doc, vid, "id")

    storage = current_app.config["STORAGE_DIR"]
    result = run_pipeline(
        storage / "uploads" / selfie_file,
        storage / "uploads" / id_file,
        verification_id=vid,
        thresholds=current_app.config["THRESHOLDS"],
        weights_dir=current_app.config["WEIGHTS_DIR"],
        heatmap_dir=storage / "heatmaps",
    )

    v = Verification(
        id=vid,
        selfie_file=selfie_file,
        id_file=id_file,
        liveness_score=result["scores"]["liveness"],
        deepfake_score=result["scores"]["deepfake"],
        match_score=result["scores"]["match"],
        quality_issues=result["quality_issues"],
        decision=result["decision"],
        reasons=result["reasons"],
        heatmaps=result["heatmaps"],
    )
    db.session.add(v)
    db.session.commit()

    # The customer sees the outcome and reasons, not raw scores or heatmaps.
    return jsonify(
        id=v.id,
        decision=v.decision,
        reasons=[r["message"] for r in v.reasons],
    ), 201


# --- Compliance dashboard ---------------------------------------------------
# TODO: protect these routes with officer authentication before any real use;
# they expose biometric images.


@api.get("/verifications")
def list_verifications():
    status = request.args.get("status")
    rows = Verification.query.order_by(Verification.created_at.desc()).all()
    items = [v.to_dict() for v in rows]
    if status:
        items = [i for i in items if i["status"] == status]
    return jsonify(items)


@api.get("/verifications/<vid>")
def get_verification(vid):
    v = db.get_or_404(Verification, vid, description="Verification not found.")
    return jsonify(v.to_dict())


@api.post("/verifications/<vid>/review")
def review_verification(vid):
    v = db.get_or_404(Verification, vid, description="Verification not found.")
    data = request.get_json(silent=True) or {}
    decision = data.get("decision")
    if decision not in ("approve", "reject"):
        abort(400, description="decision must be 'approve' or 'reject'.")
    notes = (data.get("notes") or "").strip()
    if not notes:
        abort(400, description="Review notes are required for the audit log.")

    v.reviewer_decision = decision
    v.reviewer_notes = notes
    v.reviewed_at = datetime.now(timezone.utc)
    db.session.commit()
    return jsonify(v.to_dict())


@api.get("/files/<kind>/<path:filename>")
def get_file(kind, filename):
    if kind not in ALLOWED_KINDS:
        abort(404, description="Unknown file type.")
    return send_from_directory(current_app.config["STORAGE_DIR"] / kind, filename)

import uuid
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def _now():
    return datetime.now(timezone.utc)


class Verification(db.Model):
    """One KYC verification attempt and its audit record."""

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at = db.Column(db.DateTime(timezone=True), default=_now)

    selfie_file = db.Column(db.String(255), nullable=False)
    id_file = db.Column(db.String(255), nullable=False)

    liveness_score = db.Column(db.Float)
    deepfake_score = db.Column(db.Float)
    match_score = db.Column(db.Float)
    quality_issues = db.Column(db.JSON, default=list)

    decision = db.Column(db.String(10), nullable=False)  # approve | reject | refer
    reasons = db.Column(db.JSON, default=list)
    heatmaps = db.Column(db.JSON, default=dict)  # {"liveness": "file.png", ...}

    # Manual review by a compliance officer
    reviewer_decision = db.Column(db.String(10))  # approve | reject
    reviewer_notes = db.Column(db.Text)
    reviewed_at = db.Column(db.DateTime(timezone=True))

    @property
    def status(self):
        if self.reviewer_decision:
            return "reviewed"
        return "pending_review" if self.decision == "refer" else "auto"

    @property
    def final_decision(self):
        return self.reviewer_decision or self.decision

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "selfie_file": self.selfie_file,
            "id_file": self.id_file,
            "scores": {
                "liveness": self.liveness_score,
                "deepfake": self.deepfake_score,
                "match": self.match_score,
            },
            "quality_issues": self.quality_issues or [],
            "decision": self.decision,
            "reasons": self.reasons or [],
            "heatmaps": self.heatmaps or {},
            "status": self.status,
            "final_decision": self.final_decision,
            "review": {
                "decision": self.reviewer_decision,
                "notes": self.reviewer_notes,
                "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
            },
        }

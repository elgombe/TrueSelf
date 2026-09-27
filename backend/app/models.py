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

    liveness_score = db.Column(db.Float)  # head-movement challenge (fraction passed)
    antispoof_score = db.Column(db.Float)  # passive PAD model, P(live)
    deepfake_score = db.Column(db.Float)
    match_score = db.Column(db.Float)
    quality_issues = db.Column(db.JSON, default=list)

    decision = db.Column(db.String(10), nullable=False)  # approve | reject | refer
    reasons = db.Column(db.JSON, default=list)
    heatmaps = db.Column(db.JSON, default=dict)  # {"liveness": "file.png", ...}
    # Head-movement challenge: {"steps": [{action, passed, measure, similarity, problem, file}], ...}
    liveness_detail = db.Column(db.JSON)

    # Manual review by a compliance officer
    reviewer_decision = db.Column(db.String(10))  # approve | reject
    reviewer_notes = db.Column(db.Text)
    reviewed_at = db.Column(db.DateTime(timezone=True))
    reviewer_id = db.Column(db.String(36))  # Officer.id
    reviewer_name = db.Column(db.String(120))  # copied, so the audit record survives account changes
    # Explainability study (RQ5): which dashboard mode the officer used and how
    # long they spent on the case before deciding.
    review_mode = db.Column(db.String(10))  # full | minimal
    review_seconds = db.Column(db.Float)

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
                "antispoof": self.antispoof_score,
                "deepfake": self.deepfake_score,
                "match": self.match_score,
            },
            "quality_issues": self.quality_issues or [],
            "decision": self.decision,
            "reasons": self.reasons or [],
            "heatmaps": self.heatmaps or {},
            "liveness_detail": self.liveness_detail,
            "status": self.status,
            "final_decision": self.final_decision,
            "review": {
                "decision": self.reviewer_decision,
                "notes": self.reviewer_notes,
                "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
                "reviewer": self.reviewer_name,
                "mode": self.review_mode,
                "seconds": self.review_seconds,
            },
        }


class Officer(db.Model):
    """A compliance officer who can sign in to the dashboard. Created from the
    command line only (flask --app run create-officer); there is no sign-up."""

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email = db.Column(db.String(254), unique=True, nullable=False)
    name = db.Column(db.String(120), nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=_now)
    last_login_at = db.Column(db.DateTime(timezone=True))

    def set_password(self, password):
        from werkzeug.security import generate_password_hash

        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        from werkzeug.security import check_password_hash

        return check_password_hash(self.password_hash, password)

    def to_dict(self):
        return {"id": self.id, "email": self.email, "name": self.name}


class LivenessChallenge(db.Model):
    """A one-time, short-lived head-movement sequence issued to the browser."""

    TTL_SECONDS = 180

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at = db.Column(db.DateTime(timezone=True), default=_now)
    steps = db.Column(db.JSON, nullable=False)
    used = db.Column(db.Boolean, default=False, nullable=False)

    def is_expired(self):
        created = self.created_at
        if created.tzinfo is None:  # SQLite drops the timezone
            created = created.replace(tzinfo=timezone.utc)
        return (_now() - created).total_seconds() > self.TTL_SECONDS


def add_missing_columns():
    """Tiny dev migration: add new nullable columns to existing SQLite tables.

    db.create_all() creates new tables but never alters existing ones.
    """
    inspector = db.inspect(db.engine)
    with db.engine.begin() as conn:
        for table in db.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            existing = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name not in existing and column.nullable:
                    ddl = column.type.compile(db.engine.dialect)
                    conn.execute(db.text(f'ALTER TABLE {table.name} ADD COLUMN "{column.name}" {ddl}'))

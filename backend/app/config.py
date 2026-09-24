import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'trueself.db'}"
    )
    STORAGE_DIR = BASE_DIR / "storage"
    WEIGHTS_DIR = BASE_DIR / "weights"
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB per request
    # Dev default: the Astro site on any localhost port. Set CORS_ORIGINS
    # (comma-separated) to the real frontend origin when deploying.
    CORS_ORIGINS = (
        os.environ["CORS_ORIGINS"].split(",")
        if os.environ.get("CORS_ORIGINS")
        else [r"http://localhost:\d+", r"http://127\.0\.0\.1:\d+"]
    )

    # Decision thresholds. Tune these from the evaluation results
    # (APCER/BPCER trade-off) rather than by hand.
    #   liveness: P(live)            higher is better
    #   deepfake: P(fake)            lower is better
    #   match:    ArcFace cosine sim higher is better
    THRESHOLDS = {
        "liveness": {"approve": 0.80, "reject": 0.40},
        "deepfake": {"approve": 0.20, "reject": 0.60},
        "match": {"approve": 0.45, "reject": 0.25},
    }

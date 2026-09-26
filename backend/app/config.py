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
    #   liveness:  head-movement challenge, fraction of checks passed
    #   antispoof: P(live) from the passive PAD model, higher is better
    #   deepfake: P(fake)            lower is better
    #   match:    ArcFace cosine sim higher is better
    #
    # deepfake: set for weights/deepfake.pt (EfficientNet-B0 trained on
    # OpenForensics + 140k StyleGAN, 2026-09-25) from its validation set:
    # approve = 1st percentile of fake scores, reject = 99th percentile of real
    # scores. On the held-out test set: 0.9% of fakes auto-approved, 0.8% of
    # real faces auto-rejected, 12% referred. Re-derive when the model changes.
    THRESHOLDS = {
        "liveness": {"approve": 0.80, "reject": 0.40},
        # antispoof: weights/antispoof.pt (EfficientNet-B0, CelebA-Spoof + LCC-FASD,
        # "fit" crops with no black padding, 2026-09-26). Val (carved from
        # training subjects) was too easy to set an operating point, so
        # thresholds were set on half of the test sets (split by subject /
        # recording block): approve = 99th pct of attack P(live), reject = 1st
        # pct of live P(live). On the other, held-out half: 0.6% of attacks
        # auto-approved, 1.1% of live faces auto-rejected (LCC-FASD alone: 18%
        # of only 100), 42% of live faces auto-approved, 31% referred.
        # Re-derive when the model changes.
        "antispoof": {"approve": 0.961, "reject": 0.351},
        "deepfake": {"approve": 0.044, "reject": 0.97},
        "match": {"approve": 0.45, "reject": 0.25},
    }

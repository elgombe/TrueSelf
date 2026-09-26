"""Shared pieces for the detector training / evaluation scripts (deepfake and
presentation-attack detection share one pipeline: label 1 = attack)."""

import csv
import io
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))  # reuse the backend's face cropping

from app.pipeline.classifier import CROP_MODES, FORMAT, center_crop, load_checkpoint, prepare_face  # noqa: E402,F401

# Crops + manifest. Set TRUESELF_ML_DATA to keep them outside a synced folder
# (e.g. OneDrive), since extraction writes tens of thousands of files.
DATA_DIR = Path(os.environ.get("TRUESELF_ML_DATA", ROOT / "ml" / "data"))
WEIGHTS = ROOT / "backend" / "weights"
TASKS = {"deepfake": WEIGHTS / "deepfake.pt", "pad": WEIGHTS / "antispoof.pt"}
DEFAULT_CKPT = TASKS["deepfake"]

# Crop geometry baked into every checkpoint (and so used at inference).
# The margin is chosen per dataset at extraction time and recorded in the
# manifest. More context would help presentation-attack detection (print
# edges, screen bezels), but the public PAD sets (CelebA-Spoof, LCC-FASD) ship
# tight face crops: a wide margin would be mostly black padding in training yet
# real background at inference. 0.2 stays inside those crops.
MARGIN = 0.3
PAD_MARGIN = 0.2
RESIZE = 256
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# label: 1 = attack (fake face / spoof); method: manipulation or attack type
MANIFEST_FIELDS = ["path", "label", "video_id", "dataset", "method", "split", "margin", "crop"]


# --- manifest ---------------------------------------------------------------

def read_manifest(path, datasets=None, splits=None):
    with open(path, newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["margin"] = float(r.get("margin") or MARGIN)  # rows from before the column existed
        r["crop"] = r.get("crop") or "pad"
    if datasets:
        rows = [r for r in rows if r["dataset"] in datasets]
    if splits:
        rows = [r for r in rows if r["split"] in splits]
    return rows


def append_manifest(path, rows):
    path = Path(path)
    if path.exists():
        with open(path, newline="", encoding="utf8") as f:
            header = next(csv.reader(f), [])
        if header != MANIFEST_FIELDS:  # older manifest: rewrite once with the new columns
            old = read_manifest(path)
            with open(path, "w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


# --- degradations (training augmentation + robustness evaluation) -----------

def jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def downscale(img, factor):
    w, h = img.size
    small = img.resize((max(8, int(w * factor)), max(8, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def blur(img, radius):
    return img.filter(ImageFilter.GaussianBlur(radius))


# Conditions for the robustness sweep (research question 3).
PERTURBATIONS = {
    "clean": lambda im: im,
    "jpeg90": lambda im: jpeg(im, 90),
    "jpeg70": lambda im: jpeg(im, 70),
    "jpeg50": lambda im: jpeg(im, 50),
    "jpeg30": lambda im: jpeg(im, 30),
    "down0.5": lambda im: downscale(im, 0.5),
    "down0.25": lambda im: downscale(im, 0.25),
    "blur1.5": lambda im: blur(im, 1.5),
    "down0.5+jpeg50": lambda im: jpeg(downscale(im, 0.5), 50),
}


class Perturb:
    """Picklable reference to a PERTURBATIONS entry (DataLoader workers on
    Windows are spawned processes, which cannot receive lambdas)."""

    def __init__(self, name):
        self.name = name

    def __call__(self, img):
        return PERTURBATIONS[self.name](img)


def robustness_augment(img, rng=random):
    """Entry-level-phone style degradations, applied randomly during training."""
    if rng.random() < 0.3:
        img = downscale(img, rng.uniform(0.25, 0.8))
    if rng.random() < 0.2:
        img = blur(img, rng.uniform(0.3, 1.5))
    if rng.random() < 0.5:
        img = jpeg(img, rng.randint(30, 95))
    return img


# --- dataset ----------------------------------------------------------------

class FaceDataset:
    """Face crops from a manifest -> normalised CHW float tensors."""

    def __init__(self, rows, train, perturb=None):
        self.rows, self.train, self.perturb = rows, train, perturb
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch

        r = self.rows[i]
        img = Image.open(DATA_DIR / r["path"]).convert("RGB")
        if img.size != (RESIZE, RESIZE):
            img = img.resize((RESIZE, RESIZE), Image.BICUBIC)
        if self.train:
            img = robustness_augment(img)
            x0, y0 = random.randint(0, RESIZE - IMG_SIZE), random.randint(0, RESIZE - IMG_SIZE)
            img = img.crop((x0, y0, x0 + IMG_SIZE, y0 + IMG_SIZE))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            if self.perturb:
                img = self.perturb(img)
            img = center_crop(img, IMG_SIZE)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.tensor(r["label"], dtype=torch.float32), i


# --- metrics ----------------------------------------------------------------

def metrics(labels, probs, threshold=0.5):
    """AUC, EER, accuracy and the two error rates at `threshold`.

    fake_accept_rate: fakes scored below threshold (let through)  ~ APCER
    real_reject_rate: real faces at/above threshold (turned away) ~ BPCER
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    labels, probs = np.asarray(labels), np.asarray(probs)
    out = {"n": int(len(labels)), "n_fake": int(labels.sum()), "n_real": int((1 - labels).sum())}
    if 0 < labels.sum() < len(labels):
        fpr, tpr, thr = roc_curve(labels, probs, drop_intermediate=False)
        fnr = 1 - tpr
        diff = np.abs(fnr - fpr)
        diff[0] = np.inf  # thr[0] is +inf (nothing flagged)
        ks = np.flatnonzero(diff <= diff.min() + 1e-12)
        # Every threshold t in (thr[last+1], thr[first]] gives the same errors;
        # take the middle of that range rather than an edge, which would sit
        # right against a real or fake score and not generalise.
        upper = thr[ks[0]]
        lower = thr[ks[-1] + 1] if ks[-1] + 1 < len(thr) else 0.0
        k = ks[0]
        out.update(auc=float(roc_auc_score(labels, probs)), eer=float((fpr[k] + fnr[k]) / 2),
                   eer_threshold=float((upper + lower) / 2))
    pred = probs >= threshold
    fakes, reals = labels == 1, labels == 0
    out["threshold"] = float(threshold)
    out["accuracy"] = float((pred == labels.astype(bool)).mean()) if len(labels) else None
    out["fake_accept_rate"] = float((~pred[fakes]).mean()) if fakes.any() else None
    out["real_reject_rate"] = float(pred[reals].mean()) if reals.any() else None
    return out


def iso_pad_metrics(labels, probs, methods, threshold):
    """ISO/IEC 30107-3 presentation-attack metrics (label 1 = attack).

    APCER per attack type (PAI species): attacks of that type classified as
    bona fide (score < threshold). APCER_max is the worst type, which the
    standard asks to report. BPCER: bona fide classified as attack.
    ACER = (APCER_max + BPCER) / 2. BPCER20 / BPCER100: BPCER at the threshold
    where the worst attack type's APCER is 5% / 1%.
    """
    labels, probs, methods = np.asarray(labels), np.asarray(probs), np.asarray(methods)
    bona = probs[labels == 0]
    species = sorted({str(m) for m in methods[labels == 1]})
    apcer = {m: float((probs[(labels == 1) & (methods == m)] < threshold).mean()) for m in species}
    out = {"threshold": float(threshold), "apcer": apcer,
           "n_attack": {m: int(((labels == 1) & (methods == m)).sum()) for m in species},
           "n_bona_fide": int(len(bona))}
    out["apcer_max"] = max(apcer.values()) if apcer else None
    out["bpcer"] = float((bona >= threshold).mean()) if len(bona) else None
    if out["apcer_max"] is not None and out["bpcer"] is not None:
        out["acer"] = (out["apcer_max"] + out["bpcer"]) / 2
    for name, target in (("bpcer20", 0.05), ("bpcer100", 0.01)):
        if species and len(bona):
            # Highest threshold at which every attack type keeps APCER <= target.
            t = min(float(np.quantile(probs[(labels == 1) & (methods == m)], target)) for m in species)
            out[name] = float((bona >= t).mean())
    return out


def video_level(rows, probs):
    """Average frame probabilities per video (the usual FF++/Celeb-DF protocol)."""
    by_video = {}
    for r, p in zip(rows, probs):
        key = (r["dataset"], r["video_id"])
        by_video.setdefault(key, [r["label"], []])[1].append(p)
    keys = sorted(by_video)
    return keys, [by_video[k][0] for k in keys], [float(np.mean(by_video[k][1])) for k in keys]

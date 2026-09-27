"""Estimate skin tone from a face image with the Individual Typology Angle (ITA).

ITA = arctan((L* - 50) / b*) in degrees, from the median CIELab colour of skin
patches on both cheeks (placed from the 5 facial landmarks). Categories
(Chardon et al., 1991; Del Bino et al., 2006):

    very light > 55 >= light > 41 >= intermediate > 28 >= tan > 10 >= brown > -30 >= dark

ITA depends on lighting and camera, so it is an estimate of apparent skin tone,
not a label; greyscale or strongly colour-cast images give no value.

    python ml/skin_tone.py --manifest C:/TrueSelfData/ml-data/manifest.csv --datasets stylegan --split test \
        --out C:/TrueSelfData/fairness/stylegan_test.csv
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CATEGORIES = [(55, "very light"), (41, "light"), (28, "intermediate"), (10, "tan"), (-30, "brown"), (-999, "dark")]
# Coarser groups for statistics when the finer ones are too small.
GROUP3 = {"very light": "lighter", "light": "lighter", "intermediate": "medium", "tan": "medium",
          "brown": "darker", "dark": "darker"}


def category(ita):
    if ita is None:
        return None
    return next(name for lo, name in CATEGORIES if ita > lo)


def cheek_patches(kps):
    """Two square skin patches, between each eye and mouth corner, pushed
    outwards away from the nose."""
    left_eye, right_eye, nose, mouth_l, mouth_r = np.asarray(kps, dtype=float)
    eye_dist = np.linalg.norm(right_eye - left_eye)
    size = 0.22 * eye_dist
    patches = []
    for eye, mouth in ((left_eye, mouth_l), (right_eye, mouth_r)):
        c = (eye + mouth) / 2
        c = c + (c - nose) / (np.linalg.norm(c - nose) + 1e-6) * 0.15 * eye_dist
        patches.append((int(c[0] - size / 2), int(c[1] - size / 2), int(c[0] + size / 2), int(c[1] + size / 2)))
    return patches


def ita(img, kps):
    """Median ITA of the cheek patches, or None if unusable (greyscale, tiny, off-image)."""
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    pixels = []
    for x1, y1, x2, y2 in cheek_patches(kps):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 >= 3 and y2 - y1 >= 3:
            pixels.append(rgb[y1:y2, x1:x2].reshape(-1, 3))
    if not pixels:
        return None
    px = np.concatenate(pixels)[None].astype(np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0].astype(float)
    L, b = lab[:, 0] * 100 / 255, lab[:, 2] - 128
    keep = (L > 10) & (L < 95)  # drop deep shadow and specular highlights
    if keep.sum() < 10:
        return None
    L, b = np.median(L[keep]), np.median(b[keep])
    if b < 3:  # greyscale or blue cast: ITA undefined
        return None
    return float(np.degrees(np.arctan((L - 50) / b)))


def main():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import DATA_DIR, ROOT, read_manifest
    from app.pipeline.faces import FaceAnalyzer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.csv"))
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True, help="CSV: dataset,video_id,path,label,ita,category,group")
    args = ap.parse_args()

    fa = FaceAnalyzer(ROOT / "backend" / "weights" / "insightface", det_size=(320, 320), recognition=False)
    rows = read_manifest(args.manifest, args.datasets, [args.split])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "video_id", "path", "label", "ita", "category", "group"])
        for n, r in enumerate(rows, 1):
            img = Image.open(DATA_DIR / r["path"]).convert("RGB")
            faces = fa.detect(img)
            v = ita(img, faces[0].kps) if faces else None
            cat = category(v)
            w.writerow([r["dataset"], r["video_id"], r["path"], r["label"], "" if v is None else f"{v:.1f}",
                        cat or "", GROUP3.get(cat, "")])
            if n % 1000 == 0:
                print(f"  {n}/{len(rows)}", flush=True)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

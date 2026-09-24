"""Build a tiny synthetic real/fake image set to smoke-test the ML pipeline.

    python ml/make_smoke_dataset.py
    python ml/extract_faces.py folder --root ml/data/smoke_src --name smoke --split auto
    python ml/train.py --train-datasets smoke --epochs 2 --out ml/data/smoke.pt

"Fakes" are crude face pastes (one person's face blended onto another with a
feathered ellipse) — enough to prove the plumbing works end to end, useless as
a real deepfake detector. Uses insightface's bundled sample photos only.
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from common import DATA_DIR, ROOT
from app.pipeline.faces import FaceAnalyzer
from app.pipeline.preprocess import crop_face

N_PER_CLASS = 120


def jitter(img, rng):
    img = img.rotate(rng.uniform(-6, 6), resample=Image.BICUBIC)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def paste_face(target, target_face, source, source_face, rng):
    """Blend source's face onto target's face box with a feathered ellipse."""
    x1, y1, x2, y2 = (int(v) for v in target_face.bbox)
    w, h = x2 - x1, y2 - y1
    donor = crop_face(source, source_face.bbox, margin=0.0).resize((w, h), Image.BICUBIC)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse((w * 0.08, h * 0.05, w * 0.92, h * 0.98), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(2, w // rng.randint(10, 20))))
    out = target.copy()
    out.paste(donor, (x1, y1), mask)
    return out


def main():
    rng = random.Random(0)
    samples = ROOT / "backend" / ".venv" / "Lib" / "site-packages" / "insightface" / "data" / "images"
    detector = FaceAnalyzer(ROOT / "backend" / "weights" / "insightface", recognition=False)

    people = []  # (context image around one face, that face)
    for name in ("t1.jpg", "Tom_Hanks_54745.png"):
        img = Image.open(samples / name).convert("RGB")
        for f in detector.detect(img):
            ctx = crop_face(img, f.bbox, margin=1.0)
            ctx = ctx.resize((ctx.width * 3, ctx.height * 3), Image.LANCZOS)
            faces = detector.detect(ctx)
            if faces:
                people.append((ctx, faces[0]))
    print(f"{len(people)} source faces")

    out = DATA_DIR / "smoke_src"
    for label in ("real", "fake"):
        (out / label).mkdir(parents=True, exist_ok=True)
    for k in range(N_PER_CLASS):
        ctx, _ = people[k % len(people)]
        jitter(ctx, rng).save(out / "real" / f"p{k % len(people)}_{k:03d}.jpg", quality=90)

        ti, si = rng.sample(range(len(people)), 2)
        (target, tface), (source, sface) = people[ti], people[si]
        jitter(paste_face(target, tface, source, sface, rng), rng).save(
            out / "fake" / f"p{ti}_from{si}_{k:03d}.jpg", quality=90)
    print(f"Wrote {N_PER_CLASS} real + {N_PER_CLASS} fake images to {out}")


if __name__ == "__main__":
    main()

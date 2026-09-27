"""Calibrate and evaluate selfie-vs-ID face matching (ArcFace, as in the backend).

    python ml/match_eval.py --root C:/TrueSelfData/raw/celeba-spoof/dataset --subjects 1500

Genuine pairs are two different photos of one person, impostor pairs photos of
two people. One side of every pair is a normal photo ("selfie"); the other is
put through an ID-portrait simulation: resized so the face is only N px wide
(a printed portrait photographed by a phone), softened, lower contrast, JPEG,
and half of them greyscale (older Zimbabwean IDs carry black-and-white
portraits). Faces are detected and embedded with the backend's FaceAnalyzer,
so the numbers apply to production.

Subjects are split into a calibration half and a report half. Thresholds are
set on the calibration half with the realistic "id" condition:
  approve = similarity above which only --target-fmr of impostors fall (0.1%)
  reject  = similarity below which only --target-fnmr of genuine pairs fall (1%)
and every condition is reported on the other half: EER, FNMR at FMR 1e-2 /
1e-3 / 1e-4, face-detection failures, and the approve/refer/reject rates.

--layout celebaspoof expects <root>/<split>/<subject>/live/*; --layout folders
expects <root>/<subject>/* (one folder of photos per person).
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from common import ROOT, jpeg

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SIZES = (32, 48, 64, 96)


def subjects_from(root, layout):
    root = Path(root)
    if layout == "celebaspoof":
        dirs = [d / "live" for split in sorted(root.iterdir()) if split.is_dir() for d in sorted(split.iterdir())]
    else:
        dirs = sorted(d for d in root.iterdir() if d.is_dir())
    for d in dirs:
        if d.is_dir():
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXT)
            if files:
                yield d.parent.name if layout == "celebaspoof" else d.name, files


def id_portrait(img, bbox, face_px, grey, rng):
    """Simulate a printed ID portrait photographed by a phone."""
    x1, y1, x2, y2 = bbox
    cx, cy, fw = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    half = fw * 0.9  # passport-style framing around the face
    crop = img.crop((int(cx - half), int(cy - half * 1.15), int(cx + half), int(cy + half * 1.15)))
    scale = face_px / fw
    crop = crop.resize((max(8, int(crop.width * scale)), max(8, int(crop.height * scale))), Image.BILINEAR)
    crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.75, 0.95))
    if grey:
        crop = ImageOps.grayscale(crop).convert("RGB")
    return jpeg(crop, rng.randint(55, 80))


def half_of(subject):
    return int(hashlib.md5(subject.encode()).hexdigest(), 16) % 2  # 0 = calibration, 1 = report


def rates(gen, imp, approve, reject):
    """Share of genuine / impostor pairs approved, referred, rejected (NaN score = no face = refer)."""
    out = {}
    for name, s in (("genuine", gen), ("impostor", imp)):
        ok = ~np.isnan(s)
        out[name] = {"approved": float((ok & (s >= approve)).mean()), "rejected": float((ok & (s <= reject)).mean()),
                     "referred": float((~ok | ((s > reject) & (s < approve))).mean())}
    return out


def fnmr_at_fmr(gen, imp, fmr):
    t = float(np.quantile(imp[~np.isnan(imp)], 1 - fmr))
    return t, float((np.nan_to_num(gen, nan=-1) < t).mean())


def eer(gen, imp):
    g, i = np.nan_to_num(gen, nan=-1), np.nan_to_num(imp, nan=-1)
    ts = np.linspace(-0.2, 1.0, 1201)
    fnmr = np.array([(g < t).mean() for t in ts])
    fmr = np.array([(i >= t).mean() for t in ts])
    k = int(np.argmin(np.abs(fnmr - fmr)))
    return float((fnmr[k] + fmr[k]) / 2), float(ts[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--layout", choices=["celebaspoof", "folders"], default="celebaspoof")
    ap.add_argument("--subjects", type=int, default=1500)
    ap.add_argument("--target-fmr", type=float, default=0.001, help="impostors allowed through at approve")
    ap.add_argument("--target-fnmr", type=float, default=0.01, help="genuine pairs rejected at reject")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--det-size", type=int, default=640, help="detector input size (320 is ~3x faster)")
    ap.add_argument("--out", default=str(ROOT / "ml" / "reports" / ("match-" + time.strftime("%Y%m%d-%H%M%S"))))
    args = ap.parse_args()

    from app.pipeline.faces import FaceAnalyzer

    rng = random.Random(args.seed)
    fa = FaceAnalyzer(ROOT / "backend" / "weights" / "insightface", det_size=(args.det_size, args.det_size))
    pool = [(s, f) for s, f in subjects_from(args.root, args.layout) if len(f) >= 4]
    rng.shuffle(pool)
    conditions = ["clean", "id"] + [f"id_{px}px" for px in SIZES]

    subj, selfie, idside = [], [], {c: [] for c in conditions}  # 2 selfie + 2 ID images per subject
    paths = []  # [selfie0, selfie1, id0, id1] per subject, for inspecting pairs later
    t0 = time.time()
    for s, files in pool:
        if len(subj) >= args.subjects:
            break
        picks = rng.sample(files, 4)
        imgs = [Image.open(p).convert("RGB") for p in picks]
        dets = [fa.detect(im) for im in imgs]
        if not all(dets):
            continue
        subj.append(s)
        paths.append([str(p) for p in picks])
        selfie.append([dets[0][0].embedding, dets[1][0].embedding])
        for c in conditions:
            row = []
            for im, d in zip(imgs[2:], dets[2:]):
                if c == "clean":
                    e = d[0].embedding
                else:
                    px = int(c.split("_")[1][:-2]) if c != "id" else rng.randint(64, 110)
                    grey = rng.random() < 0.5 if c == "id" else False
                    faces = fa.detect(id_portrait(im, d[0].bbox, px, grey, rng))
                    e = faces[0].embedding if faces else None
                row.append(e)
            idside[c].append(row)
        if len(subj) % 100 == 0:
            print(f"  {len(subj)} subjects embedded ({time.time() - t0:.0f}s)", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Save every embedding so thresholds can be re-derived without re-embedding
    # (missing ID faces are stored as NaN rows).
    np.savez_compressed(out / "embeddings.npz", subjects=np.array(subj), paths=np.array(paths),
                        selfie=np.array(selfie, dtype=np.float32),
                        **{f"id_{c}": np.array([[np.full(512, np.nan) if e is None else e for e in row]
                                                 for row in idside[c]], dtype=np.float32) for c in conditions})
    halves = np.array([half_of(s) for s in subj])
    sel = np.array(selfie, dtype=np.float32)  # (S, 2, 512)
    print(f"{len(subj)} subjects: {int((halves == 0).sum())} calibration / {int((halves == 1).sum())} report")

    def scores(cond, h):
        idx = np.flatnonzero(halves == h)
        emb = idside[cond]
        missing = np.array([[e is None for e in emb[i]] for i in idx])
        ide = np.array([[np.zeros(512) if e is None else e for e in emb[i]] for i in idx], dtype=np.float32)
        a = sel[idx].reshape(-1, 512)  # selfies, subject-major
        b = ide.reshape(-1, 512)
        sim = a @ b.T
        sim[:, missing.reshape(-1)] = np.nan  # ID portrait with no detected face
        owner_a, owner_b = np.repeat(np.arange(len(idx)), 2), np.repeat(np.arange(len(idx)), 2)
        same = owner_a[:, None] == owner_b[None, :]
        gen = np.array([sim[2 * k + j, 2 * k + j] for k in range(len(idx)) for j in range(2)])  # s_j vs id_j
        return gen, sim[~same], float(missing.mean())

    gen_c, imp_c, _ = scores("id", 0)
    approve = float(np.nanquantile(imp_c, 1 - args.target_fmr))
    reject = float(np.nanquantile(gen_c, args.target_fnmr))
    print(f"\nCALIBRATED on half 0 ('id'): approve >= {approve:.3f}  reject <= {reject:.3f}"
          + ("   (bands overlap!)" if reject >= approve else ""))

    report = {"subjects": len(subj), "approve": approve, "reject": reject, "target_fmr": args.target_fmr,
              "target_fnmr": args.target_fnmr, "conditions": {}}
    for c in conditions:
        gen, imp, miss = scores(c, 1)
        e, e_t = eer(gen, imp)
        m = {"n_genuine": int(len(gen)), "n_impostor": int(len(imp)), "no_face": miss, "eer": e, "eer_threshold": e_t,
             "genuine_mean": float(np.nanmean(gen)), "impostor_mean": float(np.nanmean(imp)),
             "rates": rates(gen, imp, approve, reject)}
        for fmr in (1e-2, 1e-3, 1e-4):
            m[f"fnmr@fmr{fmr:g}"] = fnmr_at_fmr(gen, imp, fmr)[1]
        report["conditions"][c] = m
        r = m["rates"]
        print(f"{c:9s} EER {100 * e:5.2f}%  FNMR@FMR1e-3 {100 * m['fnmr@fmr0.001']:5.2f}%  no-face {100 * miss:4.1f}% | "
              f"genuine approved {100 * r['genuine']['approved']:5.1f}% rejected {100 * r['genuine']['rejected']:4.1f}% | "
              f"impostor approved {100 * r['impostor']['approved']:5.2f}%", flush=True)

    (out / "report.json").write_text(json.dumps(report, indent=2))
    md = ["# Selfie-vs-ID face matching (ArcFace)", "",
          f"{len(subj)} subjects; thresholds set on the calibration half with the realistic `id` condition "
          f"(approve at FMR {args.target_fmr:g} -> **{approve:.3f}**, reject at FNMR {args.target_fnmr:g} -> "
          f"**{reject:.3f}**); everything below is on the held-out report half.", "",
          "| ID side | EER | FNMR@FMR1e-2 | FNMR@FMR1e-3 | FNMR@FMR1e-4 | No face | Genuine approved | Genuine rejected | Impostors approved |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c, m in report["conditions"].items():
        r = m["rates"]
        md.append(f"| {c} | {100 * m['eer']:.2f}% | {100 * m['fnmr@fmr0.01']:.2f}% | {100 * m['fnmr@fmr0.001']:.2f}% | "
                  f"{100 * m['fnmr@fmr0.0001']:.2f}% | {100 * m['no_face']:.1f}% | {100 * r['genuine']['approved']:.1f}% | "
                  f"{100 * r['genuine']['rejected']:.1f}% | {100 * r['impostor']['approved']:.3f}% |")
    md += ["", "`clean` = ordinary photo on both sides; `id` = ID-portrait simulation, face 64-110 px, half "
           "greyscale; `id_Npx` = face exactly N px wide, colour."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()

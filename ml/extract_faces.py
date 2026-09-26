"""Extract face crops from deepfake datasets into ml/data/ + a manifest CSV.

  FaceForensics++ (official video-level splits):
    python ml/extract_faces.py ffpp --root D:/FaceForensics --splits D:/FaceForensics/splits
  Celeb-DF v2 (its official test list; add --all to also extract the rest as train):
    python ml/extract_faces.py celebdf --root D:/Celeb-DF-v2
  A folder with real/ and fake/ sub-folders of videos or images. If it has
  train/ valid|val/ test/ sub-folders (each with real/ and fake/), those splits
  are used as-is (e.g. Kaggle "140k Real and Fake Faces"):
    python ml/extract_faces.py folder --root D:/140k/real_vs_fake/real-vs-fake --name stylegan
    python ml/extract_faces.py folder --root D:/my_faces --name local --split test
  CelebA-Spoof (presentation attacks; <split>/<subject>/{live,spoof}/ layout;
  val is carved from train by subject; margin defaults to PAD_MARGIN):
    python ml/extract_faces.py celebaspoof --root C:/TrueSelfData/raw/celeba-spoof/dataset --max-per-class 10000 --det-size 320
  LCC-FASD (presentation attacks, for cross-dataset testing):
    python ml/extract_faces.py folder --root C:/TrueSelfData/raw/lcc-fasd/LCC_FASD --name lccfasd --margin 0.2 --crop fit --det-size 320
  OpenForensics (multi-face images, real/fake label per face, COCO annotations):
    python ml/extract_faces.py openforensics --root D:/OpenForensics/Train --annotations D:/OpenForensics/Train_poly.json --split train

--split: train | val | test | auto (70/15/15) | val/test (50/50), assigned
per video/image by a stable hash so re-runs agree.
Crops use the backend's prepare_face(), so they match inference exactly.
Re-running skips videos/images already in the manifest.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image

from common import CROP_MODES, DATA_DIR, MARGIN, PAD_MARGIN, RESIZE, ROOT, append_manifest, prepare_face, read_manifest

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
LABEL_DIRS = {"real": 0, "live": 0, "fake": 1, "spoof": 1}
CELEBA_SPOOF_TYPES = {0: "live", 1: "photo", 2: "poster", 3: "a4", 4: "face_mask", 5: "upper_body_mask",
                      6: "region_mask", 7: "pc", 8: "pad", 9: "phone", 10: "3d_mask"}


def split_of_dir(name):
    """Map split-folder names (train/valid/test, LCC-FASD's *_training /
    *_development / *_evaluation, ...) to train/val/test, or None."""
    n = name.lower()
    if "train" in n:
        return "train"
    if "test" in n or "eval" in n:  # before "val": "evaluation" contains "val"
        return "test"
    if "val" in n or "dev" in n:
        return "val"
    return None
MIN_FACE_PX = 48  # skip faces too small to carry forgery traces


def assign_split(key, spec):
    if spec not in ("auto", "val/test"):
        return spec
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    if spec == "val/test":
        return "val" if h < 50 else "test"
    return "train" if h < 70 else "val" if h < 85 else "test"


def sample_frames(path, n):
    """Yield up to n evenly spaced RGB frames from a video."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    wanted = {int(i * total / n) for i in range(n)} if total else set(range(n))
    i = 0
    while wanted and cap.grab():
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            wanted.discard(i)
        i += 1
    cap.release()


# --- single-subject sources: (path, label, video_id, method, split) --------

def ffpp_jobs(root, splits_dir, compression, methods):
    split_of = {}
    for split in ("train", "val", "test"):
        for a, b in json.loads((Path(splits_dir) / f"{split}.json").read_text()):
            split_of[a] = split_of[b] = split_of[f"{a}_{b}"] = split_of[f"{b}_{a}"] = split
    real_dir = Path(root) / "original_sequences" / "youtube" / compression / "videos"
    for v in sorted(real_dir.glob("*.mp4")):
        yield v, 0, v.stem, "original", split_of.get(v.stem)
    for m in methods:
        d = Path(root) / "manipulated_sequences" / m / compression / "videos"
        for v in sorted(d.glob("*.mp4")):
            yield v, 1, v.stem, m, split_of.get(v.stem)


def celebdf_jobs(root, include_all):
    root = Path(root)
    test = {}
    for line in (root / "List_of_testing_videos.txt").read_text().split("\n"):
        if line.strip():
            flag, rel = line.split()
            test[rel] = 1 - int(flag)  # the list uses 1 = real, 0 = fake
    for rel, label in sorted(test.items()):
        yield root / rel, label, Path(rel).stem, rel.split("/")[0], "test"
    if include_all:
        for sub, label in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
            for v in sorted((root / sub).glob("*.mp4")):
                if f"{sub}/{v.name}" not in test:
                    yield v, label, v.stem, sub, "train"


def has_label_dirs(d):
    return any((d / n).is_dir() for n in LABEL_DIRS)


def folder_jobs(root, split):
    root = Path(root)
    # Use the dataset's own splits when it ships them (train/valid/test, ...).
    split_dirs = [(d, split_of_dir(d.name)) for d in sorted(root.iterdir())
                  if d.is_dir() and split_of_dir(d.name) and has_label_dirs(d)]
    sources = split_dirs or [(root, None)]
    for base, fixed in sources:
        for label_name, label in LABEL_DIRS.items():
            if not (base / label_name).is_dir():
                continue
            for f in sorted((base / label_name).rglob("*")):
                if f.suffix.lower() in VIDEO_EXT | IMAGE_EXT:
                    vid = f.relative_to(base / label_name).with_suffix("").as_posix()
                    if fixed:
                        vid = f"{base.name}/{vid}"
                    yield f, label, vid, label_name, fixed or assign_split(vid, split)


def celebaspoof_jobs(root, val_share=10):
    """<root>/{train,test}/<subject>/{live,spoof}/*.png|jpg. If the original
    *label*.json files are present anywhere under root, their spoof type
    (index 40) is used as the attack type; otherwise it is just "spoof".
    val = ~val_share% of train *subjects*, so no person is in two splits."""
    root = Path(root)
    types = {}
    for lab in root.rglob("*label*.json"):
        for rel, vec in json.loads(lab.read_text()).items():
            types[Path(rel).name] = CELEBA_SPOOF_TYPES.get(vec[40], "spoof")
    for split_dir in sorted(d for d in root.iterdir() if d.is_dir() and split_of_dir(d.name)):
        split = split_of_dir(split_dir.name)
        for subject in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            s = split
            if split == "train" and int(hashlib.md5(subject.name.encode()).hexdigest(), 16) % 100 < val_share:
                s = "val"
            for label_name, label in (("live", 0), ("spoof", 1)):
                for f in sorted((subject / label_name).glob("*")):
                    if f.suffix.lower() in IMAGE_EXT:
                        method = "live" if label == 0 else types.get(f.name, "spoof")
                        yield f, label, f"{subject.name}/{f.stem}", method, s


# --- OpenForensics: many faces per image, labelled per face ------------------

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def openforensics_jobs(images_root, annotations, split, limit_images):
    """Yield (image path, [(xyxy box, label)], image key, split) per image."""
    coco = json.loads(Path(annotations).read_text())
    fake_ids = {c["id"] for c in coco["categories"] if "fake" in c["name"].lower()}
    real_ids = {c["id"] for c in coco["categories"] if "real" in c["name"].lower()}
    if not fake_ids or not real_ids:
        raise SystemExit(f"Unexpected categories in {annotations}: {coco['categories']}")
    faces = {}
    for a in coco["annotations"]:
        if a["category_id"] in fake_ids | real_ids:
            x, y, w, h = a["bbox"]
            faces.setdefault(a["image_id"], []).append(((x, y, x + w, y + h), int(a["category_id"] in fake_ids)))
    # Index the files actually present (a download may be only some parts).
    on_disk = {p.name: p for p in Path(images_root).rglob("*") if p.suffix.lower() in IMAGE_EXT}
    n = 0
    for im in coco["images"]:
        path = on_disk.get(Path(im["file_name"]).name)
        if path is None or im["id"] not in faces:
            continue
        key = Path(im["file_name"]).stem
        yield path, faces[im["id"]], key, assign_split(key, split)
        n += 1
        if limit_images and n >= limit_images:
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["ffpp", "celebdf", "folder", "celebaspoof", "openforensics"])
    ap.add_argument("--root", required=True, help="dataset root (openforensics: folder with the images)")
    ap.add_argument("--splits", help="FF++ splits directory (train/val/test.json)")
    ap.add_argument("--compression", default="c23", help="FF++: raw, c23 or c40")
    ap.add_argument("--methods", nargs="+", default=FFPP_METHODS[:4])
    ap.add_argument("--all", action="store_true", help="Celeb-DF: also extract non-test videos as train")
    ap.add_argument("--annotations", help="openforensics: *_poly.json for these images")
    ap.add_argument("--name", help="dataset name in the manifest (default: the mode name, folder: 'folder')")
    ap.add_argument("--split", default="test", help="train | val | test | auto | val/test")
    ap.add_argument("--frames", type=int, default=32, help="frames sampled per video")
    ap.add_argument("--margin", type=float,
                    help=f"crop margin (default {MARGIN}; celebaspoof {PAD_MARGIN}); datasets used with "
                         "one model must share it")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="cap videos/images per (split, label); openforensics: cap images (0 = no cap)")
    ap.add_argument("--crop", choices=CROP_MODES,
                    help="pad: black fill past the image edge; fit: square slid/shrunk to stay inside "
                         "(default: fit for celebaspoof, else pad). Datasets used with one model must share it")
    ap.add_argument("--det-size", type=int, default=640,
                    help="face-detector input size; 320 is ~3x faster for small, face-filling images")
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.csv"))
    args = ap.parse_args()

    name = args.name or args.dataset
    if args.margin is None:
        args.margin = PAD_MARGIN if args.dataset == "celebaspoof" else MARGIN
    if args.crop is None:
        args.crop = "fit" if args.dataset == "celebaspoof" else "pad"
    margin = args.margin
    from app.pipeline.faces import FaceAnalyzer

    detector = FaceAnalyzer(ROOT / "backend" / "weights" / "insightface", det_size=(args.det_size, args.det_size),
                            recognition=False)
    done = set()
    taken = Counter()  # (split, label) -> videos/images already extracted, for --max-per-class
    if Path(args.manifest).exists():
        rows = read_manifest(args.manifest)
        done = {(r["dataset"], r["method"], r["video_id"]) for r in rows}
        for split, label, _ in {(r["split"], r["label"], r["video_id"]) for r in rows if r["dataset"] == name}:
            taken[(split, label)] += 1

    if args.dataset == "openforensics":
        if not args.annotations:
            ap.error("openforensics needs --annotations")
        return extract_openforensics(args, name, detector, done)

    if args.dataset == "ffpp":
        if not args.splits:
            ap.error("ffpp needs --splits")
        jobs = ffpp_jobs(args.root, args.splits, args.compression, args.methods)
    elif args.dataset == "celebdf":
        jobs = celebdf_jobs(args.root, args.all)
    elif args.dataset == "celebaspoof":
        jobs = celebaspoof_jobs(args.root)
    else:
        jobs = folder_jobs(args.root, args.split)
    if args.max_per_class:
        # Sample evenly across subjects/videos instead of the first N by name.
        jobs = list(jobs)
        random.Random(0).shuffle(jobs)

    n_videos = n_crops = n_skipped = 0
    for path, label, vid, method, split in jobs:
        if split is None or (name, method, vid) in done:
            continue
        if args.max_per_class and taken[(split, label)] >= args.max_per_class:
            continue
        frames = [Image.open(path).convert("RGB")] if path.suffix.lower() in IMAGE_EXT else sample_frames(path, args.frames)
        out_dir = DATA_DIR / "crops" / name / method / vid
        rows = []
        for k, frame in enumerate(frames):
            faces = detector.detect(frame)
            if not faces:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{k:03d}.jpg"
            prepare_face(frame, faces[0].bbox, margin, RESIZE, args.crop).save(out, "JPEG", quality=95)
            rows.append({"path": out.relative_to(DATA_DIR).as_posix(), "label": label, "video_id": vid,
                         "dataset": name, "method": method, "split": split, "margin": margin,
                         "crop": args.crop})
        if rows:
            append_manifest(args.manifest, rows)
            taken[(split, label)] += 1
            n_videos += 1
            n_crops += len(rows)
        else:
            n_skipped += 1
        if (n_videos + n_skipped) % 250 == 0:
            print(f"  {n_videos} videos/images, {n_crops} crops ({n_skipped} with no face)", flush=True)
    print(f"Done: {n_videos} videos/images, {n_crops} crops added; {n_skipped} had no detectable face.")


def extract_openforensics(args, name, detector, done):
    n_images = n_real = n_fake = n_unmatched = 0
    done_images = {v.split("/")[0] for d, _, v in done if d == name}
    for path, annotated, key, split in openforensics_jobs(args.root, args.annotations, args.split,
                                                          args.max_per_class):
        if key in done_images:
            continue
        img = Image.open(path).convert("RGB")
        rows = []
        # Detect with the same detector as the backend and take each detected
        # face's label from the best-overlapping annotation, so crops are
        # framed exactly as at inference.
        for k, face in enumerate(detector.detect(img)):
            x1, y1, x2, y2 = face.bbox
            if min(x2 - x1, y2 - y1) < MIN_FACE_PX:
                continue
            best = max(annotated, key=lambda a: iou(face.bbox, a[0]))
            if iou(face.bbox, best[0]) < 0.3:
                n_unmatched += 1
                continue
            label = best[1]
            vid = f"{key}/{k}"
            out = DATA_DIR / "crops" / name / ("fake" if label else "real") / key / f"{k}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            prepare_face(img, face.bbox, args.margin, RESIZE, args.crop).save(out, "JPEG", quality=95)
            rows.append({"path": out.relative_to(DATA_DIR).as_posix(), "label": label, "video_id": vid,
                         "dataset": name, "method": "fake" if label else "real", "split": split,
                         "margin": args.margin, "crop": args.crop})
            n_fake += label
            n_real += 1 - label
        if rows:
            append_manifest(args.manifest, rows)
        n_images += 1
        if n_images % 250 == 0:
            print(f"  {n_images} images: {n_real} real + {n_fake} fake faces", flush=True)
    print(f"Done: {n_images} images -> {n_real} real + {n_fake} fake faces "
          f"({n_unmatched} detections matched no annotation).")


if __name__ == "__main__":
    main()

"""Extract face crops from video datasets into ml/data/ + a manifest CSV.

  FaceForensics++ (official video-level splits):
    python ml/extract_faces.py ffpp --root D:/FaceForensics --splits D:/FaceForensics/splits
  Celeb-DF v2 (its official test list; add --all to also extract the rest as train):
    python ml/extract_faces.py celebdf --root D:/Celeb-DF-v2
  Any folder with real/ and fake/ sub-folders of videos or images (e.g. local data):
    python ml/extract_faces.py folder --root D:/my_faces --name local --split test

Crops use the backend's prepare_face(), so they match inference exactly.
Re-running skips videos already in the manifest.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image

from common import DATA_DIR, MARGIN, RESIZE, ROOT, append_manifest, prepare_face, read_manifest

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]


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


def folder_jobs(root, split):
    for label_name, label in (("real", 0), ("fake", 1)):
        for f in sorted((Path(root) / label_name).rglob("*")):
            if f.suffix.lower() in VIDEO_EXT | IMAGE_EXT:
                vid = f.relative_to(Path(root) / label_name).with_suffix("").as_posix()
                s = split
                if split == "auto":  # stable 70/15/15 split by file name
                    h = int(hashlib.md5(vid.encode()).hexdigest(), 16) % 100
                    s = "train" if h < 70 else "val" if h < 85 else "test"
                yield f, label, vid, label_name, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["ffpp", "celebdf", "folder"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", help="FF++ splits directory (train/val/test.json)")
    ap.add_argument("--compression", default="c23", help="FF++: raw, c23 or c40")
    ap.add_argument("--methods", nargs="+", default=FFPP_METHODS[:4])
    ap.add_argument("--all", action="store_true", help="Celeb-DF: also extract non-test videos as train")
    ap.add_argument("--name", default="folder", help="folder: dataset name in the manifest")
    ap.add_argument("--split", default="test", help="folder: train/val/test or auto")
    ap.add_argument("--frames", type=int, default=32, help="frames sampled per video")
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.csv"))
    args = ap.parse_args()

    if args.dataset == "ffpp":
        if not args.splits:
            ap.error("ffpp needs --splits")
        name, jobs = "ffpp", ffpp_jobs(args.root, args.splits, args.compression, args.methods)
    elif args.dataset == "celebdf":
        name, jobs = "celebdf", celebdf_jobs(args.root, args.all)
    else:
        name, jobs = args.name, folder_jobs(args.root, args.split)

    from app.pipeline.faces import FaceAnalyzer

    detector = FaceAnalyzer(ROOT / "backend" / "weights" / "insightface", recognition=False)
    done = set()
    if Path(args.manifest).exists():
        done = {(r["dataset"], r["method"], r["video_id"]) for r in read_manifest(args.manifest)}

    n_videos = n_crops = n_skipped = 0
    for path, label, vid, method, split in jobs:
        if split is None or (name, method, vid) in done:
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
            prepare_face(frame, faces[0].bbox, MARGIN, RESIZE).save(out, "JPEG", quality=95)
            rows.append({"path": out.relative_to(DATA_DIR).as_posix(), "label": label, "video_id": vid,
                         "dataset": name, "method": method, "split": split})
        if rows:
            append_manifest(args.manifest, rows)
            n_videos += 1
            n_crops += len(rows)
        else:
            n_skipped += 1
        if (n_videos + n_skipped) % 25 == 0:
            print(f"  {n_videos} videos, {n_crops} crops ({n_skipped} with no face)", flush=True)
    print(f"Done: {n_videos} videos, {n_crops} crops added; {n_skipped} had no detectable face.")


if __name__ == "__main__":
    main()

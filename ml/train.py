"""Fine-tune a pretrained CNN as a frame-level attack detector.

    python ml/train.py --train-datasets ffpp --epochs 8                       # deepfake
    python ml/train.py --task pad --train-datasets celebaspoof --epochs 8    # presentation attacks
    python ml/train.py --arch tf_efficientnet_b4.ns_jft_in1k --batch-size 16   # bigger model

Trains on split=train, selects the epoch with the best video-level AUC on
split=val, and writes a self-describing checkpoint the backend loads directly
(backend/weights/deepfake.pt or antispoof.pt by task). Robustness augmentation (JPEG,
downscaling, blur) is always on; see common.robustness_augment.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import (DATA_DIR, FORMAT, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, RESIZE, TASKS,
                    FaceDataset, metrics, read_manifest, video_level)


def amp_dtype(device):
    """bfloat16 where supported: same exponent range as float32, so large
    activations cannot overflow (float16 tops out at 65504), and no loss
    scaling is needed. Falls back to float16 on older GPUs."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def predict(net, loader, device):
    net.eval()
    probs = np.zeros(len(loader.dataset), dtype=np.float32)
    with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"):
        for x, _, idx in loader:
            probs[idx.numpy()] = torch.sigmoid(net(x.to(device, non_blocking=True))[:, 0].float()).cpu().numpy()
    return probs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.csv"))
    ap.add_argument("--task", choices=sorted(TASKS), default="deepfake",
                    help="deepfake (label 1 = fake face) or pad (label 1 = presentation attack)")
    ap.add_argument("--train-datasets", nargs="+", default=["ffpp"])
    ap.add_argument("--arch", default="efficientnet_b0.ra_in1k", help="any timm model name")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="train on targets eps/2 and 1-eps/2; stops runaway over-confidence on easily "
                         "separable data (0.1 used for PAD)")
    ap.add_argument("--frames-per-video", type=int, default=0, help="cap frames per video per epoch (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3, help="stop after N epochs without val improvement")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="checkpoint path (default: backend/weights/<deepfake|antispoof>.pt)")
    args = ap.parse_args()
    args.out = args.out or str(TASKS[args.task])

    import timm

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = read_manifest(args.manifest, args.train_datasets, ["train"])
    val_rows = read_manifest(args.manifest, args.train_datasets, ["val"])
    if not train_rows or not val_rows:
        raise SystemExit(f"Need train and val rows for {args.train_datasets} in {args.manifest}")
    margins = {r["margin"] for r in train_rows + val_rows}
    if len(margins) != 1:
        raise SystemExit(f"Datasets were cropped with different margins {sorted(margins)}; re-extract "
                         "them with one --margin so the model sees one crop geometry.")
    margin = margins.pop()
    crops = {r["crop"] for r in train_rows + val_rows}
    if len(crops) != 1:
        raise SystemExit(f"Datasets were cropped with different --crop modes {sorted(crops)}; re-extract "
                         "them with one mode.")
    crop_mode = crops.pop()

    # Balance real/fake (FF++ has 4 fakes per real video) and optionally cap
    # frames per video so long videos do not dominate an epoch.
    labels = np.array([r["label"] for r in train_rows])
    weights = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (len(labels) - labels.sum()))
    per_epoch = len(train_rows)
    if args.frames_per_video:
        per_epoch = min(per_epoch, args.frames_per_video * len({(r["dataset"], r["video_id"]) for r in train_rows}))
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), per_epoch, replacement=True)

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(FaceDataset(train_rows, train=True), sampler=sampler, drop_last=True, **loader_kw)
    val_loader = DataLoader(FaceDataset(val_rows, train=False), shuffle=False, **loader_kw)

    net = timm.create_model(args.arch, pretrained=True, num_classes=1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warmup = max(1, len(train_loader) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and dtype == torch.float16)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    print(f"{args.arch} on {device} ({str(dtype).split('.')[-1]}): {len(train_rows)} train frames "
          f"({per_epoch}/epoch), {len(val_rows)} val frames", flush=True)
    best, best_epoch, history = -1.0, -1, []
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, running = time.time(), 0.0
        for step, (x, y, _) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y = y * (1 - args.label_smoothing) + args.label_smoothing / 2
            with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                loss = loss_fn(net(x)[:, 0], y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running / step:.4f}", flush=True)

        probs = predict(net, val_loader, device)
        if not np.isfinite(probs).all():
            raise SystemExit(f"epoch {epoch}: {int((~np.isfinite(probs)).sum())} non-finite validation "
                             "predictions; training diverged (try a lower --lr or --label-smoothing 0.1)")
        _, v_labels, v_probs = video_level(val_rows, probs)
        frame_m = metrics([r["label"] for r in val_rows], probs)
        video_m = metrics(v_labels, v_probs)
        history.append({"epoch": epoch, "train_loss": running / len(train_loader),
                        "val_frame_auc": frame_m.get("auc"), "val_video_auc": video_m.get("auc"),
                        "seconds": round(time.time() - t0)})
        print(f"epoch {epoch}: loss {running / len(train_loader):.4f}  val AUC frame {frame_m.get('auc', 0):.4f} "
              f"video {video_m.get('auc', 0):.4f}  ({time.time() - t0:.0f}s)", flush=True)

        score = video_m.get("auc", 0.0)
        if score > best:
            best, best_epoch = score, epoch
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "format": FORMAT, "task": args.task, "arch": args.arch, "state_dict": net.state_dict(),
                "margin": margin, "crop": crop_mode, "resize": RESIZE, "img_size": IMG_SIZE,
                "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                "trained_on": args.train_datasets, "epoch": epoch,
                "val_frame": frame_m, "val_video": video_m,
                # Operating point where fakes accepted == reals rejected on val
                "eer_threshold": frame_m.get("eer_threshold"),
                "history": history, "args": vars(args),
            }, args.out)
            print(f"  saved best -> {args.out}", flush=True)
        elif epoch - best_epoch >= args.patience:
            print(f"No val improvement for {args.patience} epochs; stopping.")
            break

    Path(args.out).with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    print(f"Best val video AUC {best:.4f} at epoch {best_epoch}.")


if __name__ == "__main__":
    main()

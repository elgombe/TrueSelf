"""Evaluate a deepfake checkpoint: in-/cross-dataset, robustness and fairness.

    python ml/evaluate.py --datasets ffpp celebdf
    python ml/evaluate.py --datasets ffpp celebdf --robustness
    python ml/evaluate.py --datasets local --groups ml/data/skin_tone.csv

Writes report.json and report.md to ml/reports/<timestamp>/.

--groups: CSV with columns dataset,video_id,group (e.g. Monk skin tone bins).
Per-group real_reject_rate is the fairness figure that matters most: genuine
customers of one group being turned away more often than another.
The threshold defaults to the checkpoint's validation EER threshold.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import DATA_DIR, DEFAULT_CKPT, PERTURBATIONS, ROOT, FaceDataset, Perturb, metrics, read_manifest, video_level
from train import predict


def load(ckpt_path, device):
    import timm

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = timm.create_model(ckpt["arch"], pretrained=False, num_classes=1)
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval(), ckpt


def fmt(v):
    return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.csv"))
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, help="decision threshold (default: checkpoint val EER threshold)")
    ap.add_argument("--robustness", action="store_true", help="also run the degradation sweep")
    ap.add_argument("--groups", help="CSV dataset,video_id,group for per-group (fairness) metrics")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "ml" / "reports" / time.strftime("%Y%m%d-%H%M%S")))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load(args.ckpt, device)
    threshold = args.threshold if args.threshold is not None else (ckpt.get("eer_threshold") or 0.5)
    groups = {}
    if args.groups:
        with open(args.groups, newline="", encoding="utf8") as f:
            groups = {(r["dataset"], r["video_id"]): r["group"] for r in csv.DictReader(f)}

    report = {"checkpoint": str(args.ckpt), "arch": ckpt["arch"], "trained_on": ckpt.get("trained_on"),
              "threshold": threshold, "split": args.split, "datasets": {}, "robustness": {}, "groups": {}}
    conditions = list(PERTURBATIONS) if args.robustness else ["clean"]

    for ds in args.datasets:
        rows = read_manifest(args.manifest, [ds], [args.split])
        if not rows:
            print(f"! no {args.split} rows for {ds}; skipping")
            continue
        for cond in conditions:
            loader = DataLoader(FaceDataset(rows, train=False, perturb=None if cond == "clean" else Perturb(cond)),
                                batch_size=args.batch_size, num_workers=args.workers)
            probs = predict(net, loader, device)
            keys, v_labels, v_probs = video_level(rows, probs)
            video_m = metrics(v_labels, v_probs, threshold)
            if cond == "clean":
                report["datasets"][ds] = {"frame": metrics([r["label"] for r in rows], probs, threshold),
                                          "video": video_m}
                for g in sorted({groups.get(k) for k in keys} - {None}):
                    idx = [i for i, k in enumerate(keys) if groups.get(k) == g]
                    report["groups"][f"{ds}/{g}"] = metrics([v_labels[i] for i in idx], [v_probs[i] for i in idx],
                                                            threshold)
            report["robustness"].setdefault(cond, {})[ds] = video_m.get("auc")
            print(f"{ds:>10} {cond:>15}: video AUC {fmt(video_m.get('auc'))}  EER {fmt(video_m.get('eer'))}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))

    trained = set(ckpt.get("trained_on") or [])
    md = [f"# Deepfake detector evaluation", "",
          f"Checkpoint `{ckpt['arch']}` trained on {', '.join(sorted(trained)) or '?'}; "
          f"split `{args.split}`; threshold {threshold:.3f}.", "",
          "| Dataset | Setting | Video AUC | Video EER | Frame AUC | Accuracy | Fakes accepted | Reals rejected |",
          "|---|---|---|---|---|---|---|---|"]
    for ds, m in report["datasets"].items():
        v, f = m["video"], m["frame"]
        md.append(f"| {ds} | {'in-dataset' if ds in trained else 'cross-dataset'} | {fmt(v.get('auc'))} | "
                  f"{fmt(v.get('eer'))} | {fmt(f.get('auc'))} | {fmt(v['accuracy'])} | "
                  f"{fmt(v['fake_accept_rate'])} | {fmt(v['real_reject_rate'])} |")
    if args.robustness:
        md += ["", "## Robustness (video AUC)", "", "| Condition | " + " | ".join(report["datasets"]) + " |",
               "|---|" + "---|" * len(report["datasets"])]
        for cond, per in report["robustness"].items():
            md.append(f"| {cond} | " + " | ".join(fmt(per.get(ds)) for ds in report["datasets"]) + " |")
    if report["groups"]:
        md += ["", "## Per group (video level)", "",
               "| Group | Videos | AUC | Reals rejected | Fakes accepted |", "|---|---|---|---|---|"]
        for g, m in report["groups"].items():
            md.append(f"| {g} | {m['n']} | {fmt(m.get('auc'))} | {fmt(m['real_reject_rate'])} | "
                      f"{fmt(m['fake_accept_rate'])} |")
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()

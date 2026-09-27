"""Skin-tone fairness audit of the deployed models at their deployed thresholds.

    # anti-spoofing / deepfake: per-group outcomes on test faces with estimated skin tone
    python ml/fairness.py classifier --ckpt backend/weights/antispoof.pt --tones C:/TrueSelfData/fairness/pad_test.csv \
        --data C:/TrueSelfData/ml-data-fit --out C:/TrueSelfData/fairness/antispoof
    # face matching: per-group FNMR / within-group FMR from ml/match_eval.py embeddings
    python ml/fairness.py match --embeddings C:/TrueSelfData/reports/MATCH_celeba_v2/embeddings.npz \
        --out C:/TrueSelfData/fairness/match

Skin tone comes from ml/skin_tone.py (ITA, an estimate). Thresholds are read
from backend/app/config.py, so this measures what customers would experience.
Every rate carries a 95% Wilson interval: groups of darker-skinned faces are
often small, and a gap between two rates means little if their intervals
overlap.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

ORDER = ["very light", "light", "intermediate", "tan", "brown", "dark", "lighter", "medium", "darker", "n/a"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return "—" if p is None else f"{100 * p:.1f}% [{100 * lo:.1f}–{100 * hi:.1f}]"


def outcome(task, score, t):
    """approve / refer / reject for one score under the backend's rules."""
    if task == "deepfake":  # score = P(fake), lower is better
        return "approve" if score <= t["approve"] else "reject" if score >= t["reject"] else "refer"
    return "approve" if score >= t["approve"] else "reject" if score <= t["reject"] else "refer"


def groups_of(category, group3):
    return [g for g in (category or "n/a", group3) if g]


def classifier(args):
    import torch
    from torch.utils.data import DataLoader

    import os
    os.environ["TRUESELF_ML_DATA"] = args.data
    sys.path.insert(0, str(ROOT / "ml"))
    from app.config import Config
    from common import FaceDataset
    from evaluate import load
    from sklearn.metrics import roc_auc_score
    from train import predict

    with open(args.tones, newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load(args.ckpt, dev)
    task = ckpt["task"]
    key = "antispoof" if task == "pad" else "deepfake"
    t = Config.THRESHOLDS[key]
    p_attack = predict(net, DataLoader(FaceDataset(rows, train=False), batch_size=128, num_workers=4), dev)
    score = p_attack if task == "deepfake" else 1 - p_attack
    res = [outcome(task, s, t) for s in score]

    stats = {}
    for i, r in enumerate(rows):
        for g in groups_of(r["category"], r["group"]):
            s = stats.setdefault(g, {"gen": [], "att": [], "gen_s": [], "att_s": []})
            s["gen" if r["label"] == 0 else "att"].append(res[i])
            s["gen_s" if r["label"] == 0 else "att_s"].append(p_attack[i])

    lines = [f"# Skin-tone fairness: {key} ({ckpt['arch']}, trained on {', '.join(ckpt.get('trained_on') or [])})", "",
             f"Test faces from {', '.join(sorted({r['dataset'] for r in rows}))}; deployed thresholds {t}; "
             "skin tone = ITA estimate. Rates with 95% Wilson intervals.", "",
             "| Skin tone | Genuine n | Genuine auto-rejected | Genuine referred | Genuine auto-approved | "
             "Attacks n | Attacks auto-approved | AUC |", "|---|---|---|---|---|---|---|---|"]
    report = {"task": task, "thresholds": t, "groups": {}}
    for g in [g for g in ORDER if g in stats]:
        s = stats[g]
        ng, na = len(s["gen"]), len(s["att"])
        auc = None
        if ng and na:
            auc = float(roc_auc_score([0] * ng + [1] * na, s["gen_s"] + s["att_s"]))
        report["groups"][g] = {
            "genuine_n": ng, "attack_n": na, "auc": auc,
            **{f"genuine_{o}": s["gen"].count(o) for o in ("approve", "refer", "reject")},
            "attack_approve": s["att"].count("approve")}
        lines.append(f"| {g} | {ng} | {fmt(s['gen'].count('reject'), ng)} | {fmt(s['gen'].count('refer'), ng)} | "
                     f"{fmt(s['gen'].count('approve'), ng)} | {na} | {fmt(s['att'].count('approve'), na)} | "
                     f"{'—' if auc is None else f'{auc:.3f}'} |")
        if g == "dark":
            lines.append("|  |  |  |  |  |  |  |  |")
    write(args.out, report, lines)


def match(args):
    from PIL import Image

    sys.path.insert(0, str(ROOT / "ml"))
    from app.config import Config
    from app.pipeline.faces import FaceAnalyzer
    from skin_tone import GROUP3, category, ita

    t = Config.THRESHOLDS["match"]
    z = np.load(args.embeddings)
    subj, paths, sel, ide = z["subjects"], z["paths"], z["selfie"], z["id_id"]
    # Skin tone per subject: median ITA over their two selfie photos.
    fa = FaceAnalyzer(ROOT / "backend" / "weights" / "insightface", det_size=(320, 320), recognition=False)
    tone = []
    for k in range(len(subj)):
        vals = []
        for p in paths[k][:2]:
            img = Image.open(p).convert("RGB")
            faces = fa.detect(img)
            v = ita(img, faces[0].kps) if faces else None
            if v is not None:
                vals.append(v)
        cat = category(float(np.median(vals))) if vals else None
        tone.append((cat, GROUP3.get(cat)))
        if (k + 1) % 500 == 0:
            print(f"  skin tone for {k + 1}/{len(subj)} subjects", flush=True)

    gen = np.einsum("kjd,kjd->kj", sel, ide)  # genuine: selfie j vs ID j
    lines = ["# Skin-tone fairness: face matching (ArcFace)", "",
             f"{len(subj)} CelebA-Spoof subjects, ID side simulated; deployed thresholds {t}; skin tone = median ITA "
             "of each subject's selfies. Impostor pairs are *within* the same group (where false matches "
             "concentrate, per NIST). 95% Wilson intervals.", "",
             "| Skin tone | Subjects | Genuine pairs | Genuine auto-rejected | Genuine auto-approved | "
             "Impostor pairs | Impostors auto-approved |", "|---|---|---|---|---|---|---|"]
    report = {"thresholds": t, "groups": {}}
    for g in ORDER:
        members = np.array([k for k, (c, g3) in enumerate(tone) if g in groups_of(c, g3)])
        if len(members) == 0:
            continue
        gs = gen[members].ravel()  # NaN = no face in the ID portrait -> referred (neither count below)
        a = sel[members].reshape(-1, 512)
        b = np.nan_to_num(ide[members].reshape(-1, 512))
        sim = a @ b.T
        owner = np.repeat(np.arange(len(members)), 2)
        imp = sim[owner[:, None] != owner[None, :]]
        with np.errstate(invalid="ignore"):
            g_rej, g_app = int((gs <= t["reject"]).sum()), int((gs >= t["approve"]).sum())
        i_app = int((imp >= t["approve"]).sum())
        report["groups"][g] = {"subjects": int(len(members)), "genuine_n": int(len(gs)), "genuine_reject": g_rej,
                               "genuine_approve": g_app, "impostor_n": int(len(imp)), "impostor_approve": i_app}
        lines.append(f"| {g} | {len(members)} | {len(gs)} | {fmt(g_rej, len(gs))} | {fmt(g_app, len(gs))} | "
                     f"{len(imp)} | {fmt(i_app, len(imp))} |")
        if g == "dark":
            lines.append("|  |  |  |  |  |  |  |")
    write(args.out, report, lines)


def write(out, report, lines):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classifier")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--tones", required=True, help="CSV from ml/skin_tone.py")
    c.add_argument("--data", required=True, help="data dir the tone CSV paths are relative to")
    c.add_argument("--out", required=True)
    m = sub.add_parser("match")
    m.add_argument("--embeddings", required=True)
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    classifier(args) if args.cmd == "classifier" else match(args)


if __name__ == "__main__":
    main()

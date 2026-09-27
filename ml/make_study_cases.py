"""Create the explainability-study case set (RQ5) with known ground truth.

    python ml/make_study_cases.py --participants P01 P02 P03 P04 P05 P06 --out C:/TrueSelfData/study

Builds 16 cases from the downloaded datasets and runs each through the real
pipeline into the dashboard database, so participants review them exactly like
real cases. Reviews are final (one decision per case), so every participant
gets their own copy of the 16 cases: same images, new case records. The correct
answers go to <out>/ground_truth.csv (keep it away from participants);
<out>/participant_sheet_<code>.csv lists only that participant's references,
split into blocks A and B with the same mix of scenarios (for the
full-explanation vs decision-only comparison) and shuffled per participant.
ID documents are plain specimen cards clearly marked as such.

Scenarios (correct decision): genuine x5 (approve); print/screen spoof x3,
AI-generated face x3, face swap x2, face mismatch x3 (reject). No head-movement
challenge is recorded, so liveness shows "not run" and every case needs an
officer's decision.
"""

import argparse
import csv
import io
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

RAW = Path("C:/TrueSelfData/raw")
CELEB = RAW / "celeba-spoof" / "dataset" / "test"
K140 = RAW / "140k" / "real_vs_fake" / "real-vs-fake" / "test"
OF_CROPS = Path("C:/TrueSelfData/ml-data/crops/openforensics/fake")


def upscale(img, min_side=480):
    s = max(1.0, min_side / min(img.size))
    return img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)


def specimen_card(portrait, rng):
    """A plain specimen ID card with the portrait on it (not a real ID design)."""
    card = Image.new("RGB", (860, 540), (226, 232, 240))
    d = ImageDraw.Draw(card)
    try:
        big, small = ImageFont.truetype("arial.ttf", 30), ImageFont.truetype("arial.ttf", 20)
    except OSError:
        big = small = ImageFont.load_default()
    d.rectangle((0, 0, 860, 70), fill=(60, 72, 96))
    d.text((24, 18), "SPECIMEN IDENTITY CARD", fill="white", font=big)
    p = portrait.copy()
    p.thumbnail((230, 290))
    card.paste(p, (40, 110))
    for i, line in enumerate(["Surname: SPECIMEN", "Given names: STUDY CASE",
                              f"ID No: 00-{rng.randint(100000, 999999)} X 00", "TrueSelf research study"]):
        d.text((310, 130 + i * 44), line, fill=(40, 40, 40), font=small)
    d.text((310, 470), "SPECIMEN - NOT A REAL ID", fill=(170, 30, 30), font=small)
    return card


def assign_blocks(cases, rng):
    """Split cases into blocks A and B with each scenario spread across both
    (odd counts alternate)."""
    by_scenario = {}
    for c in cases:
        by_scenario.setdefault(c["scenario"], []).append(c)
    flip = 0
    for group in by_scenario.values():
        rng.shuffle(group)
        for i, c in enumerate(group):
            c["block"] = "AB"[(i + flip) % 2]
        flip += len(group) % 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="C:/TrueSelfData/study")
    ap.add_argument("--participants", nargs="+", required=True,
                    help="participant codes, e.g. P01 P02 ...; each gets their own copy of every case, "
                         "because reviews are final (one decision per case)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    subjects = [s for s in sorted(CELEB.iterdir()) if (s / "live").is_dir() and len(list((s / "live").iterdir())) >= 2]
    rng.shuffle(subjects)
    spoof_subjects = [s for s in subjects if (s / "spoof").is_dir()]
    fakes = sorted((K140 / "fake").glob("*.jpg"))
    swaps = sorted(OF_CROPS.rglob("*.jpg"))
    picked = []  # (scenario, selfie path, id-portrait path, description)
    for s in subjects[:5]:
        a, b = rng.sample(sorted((s / "live").iterdir()), 2)
        picked.append(("genuine", a, b, f"CelebA-Spoof subject {s.name}: two photos of the same person"))
    for s in spoof_subjects[5:8]:
        picked.append(("spoof", rng.choice(sorted((s / "spoof").iterdir())), rng.choice(sorted((s / "live").iterdir())),
                       f"CelebA-Spoof subject {s.name}: photo/screen recapture as selfie"))
    for f in rng.sample(fakes, 3):
        picked.append(("ai_generated", f, f, f"140k StyleGAN face {f.name} on both selfie and ID"))
    for f in rng.sample(swaps, 2):
        picked.append(("face_swap", f, f, f"OpenForensics swapped face {f.parent.name}"))
    for s, other in zip(subjects[10:13], subjects[20:23]):
        picked.append(("mismatch", rng.choice(sorted((s / "live").iterdir())), rng.choice(sorted((other / "live").iterdir())),
                       f"selfie subject {s.name}, ID subject {other.name}"))

    # Render every case once, so all participants see identical images.
    cases = []
    for n, (scenario, selfie_p, portrait_p, desc) in enumerate(picked, 1):
        cases.append({"case": n, "scenario": scenario, "description": desc,
                      "correct_decision": "approve" if scenario == "genuine" else "reject",
                      "selfie": upscale(Image.open(selfie_p).convert("RGB")),
                      "card": specimen_card(upscale(Image.open(portrait_p).convert("RGB"), 300), rng)})
    assign_blocks(cases, rng)

    from app import create_app

    app = create_app()  # the dashboard's own database and storage
    client = app.test_client()

    def jpg(img):
        b = io.BytesIO()
        img.save(b, "JPEG", quality=92)
        b.seek(0)
        return b

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = []
    for code in args.participants:
        prng = random.Random(f"{args.seed}-{code}")  # own case order per participant
        rows = []
        for block in "AB":
            members = [c for c in cases if c["block"] == block]
            prng.shuffle(members)
            for order, c in enumerate(members, 1):
                r = client.post("/api/verify", data={"selfie": (jpg(c["selfie"]), "selfie.jpg"),
                                                     "id_document": (jpg(c["card"]), "id.jpg")},
                                content_type="multipart/form-data").get_json()
                rows.append({"participant": code, "block": block, "order": order, "reference": r["id"][:8].upper(),
                             "verification_id": r["id"], "case": c["case"], "scenario": c["scenario"],
                             "correct_decision": c["correct_decision"], "system_decision": r["decision"],
                             "description": c["description"]})
        with open(out / f"participant_sheet_{code}.csv", "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["participant", "block", "order", "reference", "your_decision (approve/reject)", "confidence (1-5)"])
            for t in rows:
                w.writerow([code, t["block"], t["order"], t["reference"], "", ""])
        truth += rows
        print(f"  {code}: 16 cases created; system referred {sum(t['system_decision'] == 'refer' for t in rows)}", flush=True)

    with open(out / "ground_truth.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(truth[0]))
        w.writeheader()
        w.writerows(truth)
    print(f"\nGround truth: {out / 'ground_truth.csv'} (keep from participants)\n"
          f"Participant sheets: {out}/participant_sheet_<code>.csv")


if __name__ == "__main__":
    main()

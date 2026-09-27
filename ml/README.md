# TrueSelf deepfake detector (Objective 2)

Training and evaluation for the deepfake check. The backend loads the resulting
checkpoint (`backend/weights/deepfake.pt`) directly; until it exists the
deepfake check reports "not available" and every case is referred.

Run everything from the repository root in a Python environment with **CUDA
PyTorch**, timm, scikit-learn, insightface and the backend's requirements. On
this machine that is the Anaconda base environment (PyTorch 2.6 + CUDA 12.4,
RTX 3050) plus `pip install timm`:

    conda activate base
    python ml/train.py ...

The backend's own `.venv` has the small CPU-only PyTorch build, which is all
inference needs; training there would run on the CPU.

## 1. Get the datasets

Both require a short access request; use them under their licence terms.

| Dataset | Use | How to get it |
|---|---|---|
| FaceForensics++ | train / val / in-dataset test | Fill in the form at <https://github.com/ondyari/FaceForensics>; you receive a download script. Download `original` + `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures` at `c23` (and `c40` for the robustness study), plus the `splits/` folder from the repo. |
| Celeb-DF v2 | cross-dataset test (never trained on) | Request at <https://github.com/yuezunli/celeb-deepfakeforensics>. |

Openly downloadable alternatives (no request form), used for the first model:

| Dataset | What | Get it |
|---|---|---|
| 140k Real and Fake Faces | 70k real (FFHQ) + 70k StyleGAN faces, with train/valid/test splits | Kaggle `xhlulu/140k-real-and-fake-faces` (4.0 GB) |
| OpenForensics | Multi-face photos, real/fake label per face (face swaps) | Zenodo record 5528418, CC BY 4.0; e.g. `Train_part_5.zip` + `Train_poly.json`, `Val.zip` + `Val_poly.json` (5.75 GB) |

Optional: put your own videos or images in `real/` and `fake/` sub-folders
(for example locally recruited, consenting participants) and extract them with
`folder` mode for the skin-tone audit.

## 2. Extract face crops

    python ml/extract_faces.py ffpp    --root D:/FaceForensics --splits D:/FaceForensics/splits
    python ml/extract_faces.py celebdf --root D:/Celeb-DF-v2
    python ml/extract_faces.py folder  --root D:/local_faces --name local --split test

    python ml/extract_faces.py folder --root C:/TrueSelfData/raw/140k/real_vs_fake/real-vs-fake --name stylegan --max-per-class 5000
    python ml/extract_faces.py openforensics --root C:/TrueSelfData/raw/openforensics/Train --annotations C:/TrueSelfData/raw/openforensics/Train_poly.json --split train
    python ml/extract_faces.py openforensics --root C:/TrueSelfData/raw/openforensics/Val --annotations C:/TrueSelfData/raw/openforensics/Val_poly.json --split val/test

Keep data outside OneDrive or other synced folders: set
`TRUESELF_ML_DATA=C:\TrueSelfData\ml-data` so crops and the manifest go there.

32 frames per video by default (`--frames`). Crops go to `ml/data/crops/` and
rows to `ml/data/manifest.csv`. FF++ uses the official video-level splits, so no
video's frames appear in more than one split. Re-running resumes.

## 3. Train

    python ml/train.py --train-datasets ffpp --epochs 8

EfficientNet-B0 (ImageNet-pretrained) by default: small enough for CPU
inference on a commodity server. Any timm model works, e.g.
`--arch tf_efficientnet_b4.ns_jft_in1k --batch-size 16` or `--arch legacy_xception`
(the FF++ paper baseline). On an RTX 3050 (6 GB) B0 trains at batch 64 with
mixed precision.

Every batch gets random JPEG compression (q 30–95), downscaling (0.25–0.8×) and
blur, mimicking entry-level phone cameras and slow networks (research question 3).
The epoch with the best **video-level AUC on val** is saved, with its val EER
threshold, to `backend/weights/deepfake.pt`.

## 4. Evaluate

    python ml/evaluate.py --datasets ffpp celebdf --robustness
    python ml/evaluate.py --datasets local --groups ml/data/skin_tone.csv

Writes `ml/reports/<timestamp>/report.md` (+ `.json`) with:

- **In- vs cross-dataset** (RQ2): video/frame AUC, EER, accuracy, and at the
  operating threshold the rate of **fakes accepted** and **real faces rejected**
  (the deepfake analogues of APCER and BPCER).
- **Robustness sweep** (RQ3): video AUC under JPEG 90/70/50/30, downscaling
  0.5×/0.25×, blur, and downscale+JPEG.
- **Per group** (RQ4): with `--groups` (CSV `dataset,video_id,group`, e.g. Monk
  Skin Tone scale bins you annotate), the same metrics per group. Compare
  *reals rejected* across groups: that is genuine customers being turned away.

Use the report's operating point to set the deepfake thresholds in
`backend/app/config.py`.

## Smoke test (no datasets needed)

Checks the whole chain with a synthetic toy dataset (crude face pastes). The
resulting model is meaningless; do not deploy it.

    python ml/make_smoke_dataset.py
    python ml/extract_faces.py folder --root ml/data/smoke_src --name smoke --split auto
    python ml/train.py --train-datasets smoke --epochs 2 --out ml/data/smoke.pt
    python ml/evaluate.py --ckpt ml/data/smoke.pt --datasets smoke --robustness

## Results so far (2026-09-25)

EfficientNet-B0, 8 epochs on an RTX 3050, test-set AUC (1.0 perfect, 0.5 chance):

| Trained on ↓ / tested on → | OpenForensics (face swaps) | 140k (StyleGAN faces) |
|---|---|---|
| **Both (deployed)** | **0.994** | **0.991** |
| OpenForensics only | 0.995 | 0.479 |
| 140k only | 0.485 | 0.988 |

Single-source detectors are at chance on the other forgery type; training on
both fixes it for these two (RQ2). Deployed model under degradation (RQ3):
JPEG q30 0.985 / 0.962, quarter resolution 0.972 / 0.936. Thresholds in
`backend/app/config.py` come from its validation set (1% fakes approved, 1% reals
rejected); on test: 0.9% / 0.8%, 12% referred. Not yet evaluated: FF++,
Celeb-DF, real phone selfies, and per-skin-tone error rates (RQ4).

## Passive liveness / presentation-attack detection (Objective 1)

Same pipeline with `--task pad` (label 1 = attack). The model is saved to
`backend/weights/antispoof.pt` and shows up as the **Anti-spoofing** check
(P(live)) next to the head-movement liveness check.

PAD crops use a 0.2 margin (`PAD_MARGIN`) and `--crop fit`: CelebA-Spoof and
LCC-FASD ship tight face crops, and with the default black padding the first
model learned the padding pattern (Grad-CAM lit up the black corners) instead
of spoof cues. `fit` slides/shrinks the square to stay inside the image, so
every pixel is real, as in a live selfie. Every dataset used with one model
must share `--margin` and `--crop` (train.py refuses to mix them; evaluate.py
warns); the checkpoint records both so inference crops the same way.

| Dataset | Use | Get it |
|---|---|---|
| CelebA-Spoof (cropped) | train / val / in-dataset test | Kaggle `kokomi3012/celeba-spoof-cropped` (18.3 GB) |
| LCC-FASD | cross-dataset test | Kaggle `faber24/lcc-fasd` (5.2 GB) |
| OULU-NPU | standard benchmark | Signed EULA from the University of Oulu |

    python ml/extract_faces.py celebaspoof --root C:/TrueSelfData/raw/celeba-spoof/dataset --max-per-class 10000 --det-size 320
    python ml/extract_faces.py folder --root C:/TrueSelfData/raw/lcc-fasd/LCC_FASD --name lccfasd --margin 0.2 --crop fit --det-size 320
    python ml/train.py --task pad --train-datasets celebaspoof lccfasd --epochs 8 --label-smoothing 0.1
    python ml/evaluate.py --ckpt backend/weights/antispoof.pt --datasets celebaspoof lccfasd --robustness

CelebA-Spoof has no validation split, so ~10% of training *subjects* become
val (nobody appears in two splits). `--max-per-class` samples evenly across
subjects. If the original `*label*.json` files are present, their spoof type
(photo, poster, A4, masks, PC, pad, phone, 3D mask) becomes the attack type.

The report adds an **ISO/IEC 30107-3** section: APCER per attack type,
APCER_max (worst type), BPCER, ACER, and BPCER20 / BPCER100 (BPCER when the
worst type's APCER is held to 5% / 1%). Derive the `antispoof` thresholds in
`backend/app/config.py` from the validation set, as for the deepfake model.

### PAD results so far (2026-09-26)

EfficientNet-B0, bfloat16, label smoothing 0.1 (float16 overflowed: CelebA-Spoof
is easy to separate and logits reached ~4000). Test-set AUC / EER:

| Trained on | CelebA-Spoof | LCC-FASD |
|---|---|---|
| CelebA-Spoof only | 0.974 / 7.0% | 0.715 / 33.4% (cross-dataset) |
| **Both (deployed)** | **0.974 / 6.2%** | **0.956 / 9.9%** |

A CelebA-Spoof-only model accepts most unseen LCC-FASD attacks; training on
both fixes it (RQ2 again). Robustness: AUC >= 0.955 under JPEG q30,
half resolution and blur; 0.93-0.95 at quarter resolution (RQ3).

Thresholds: validation (carved from training subjects) proved too easy — its
1%/1% operating point let 8.8% of test attacks through — so the backend
thresholds were set on half of the test sets (split by subject / recording
block) and reported on the other half: 0.6% of attacks auto-approved, 1.1% of
live faces auto-rejected, 42% auto-approved, 31% referred. Held-out ISO/IEC
30107-3 at the balanced point: ACER 5.4% (CelebA-Spoof), 24% (LCC-FASD, only
100 live faces in that half). Caveats: the Kaggle CelebA-Spoof copy has no
attack-type labels, so APCER is over all attacks; CelebA-Spoof live images are
mostly studio celebrity photos, a known bias; LCC-FASD test files are
anonymised, so its halves are split by blocks of consecutive frames.

## Face matching calibration (Objective 3)

`ml/match_eval.py` calibrates the backend's ArcFace (insightface buffalo_l)
selfie-vs-ID threshold. Genuine pairs are two photos of one person, impostor
pairs two people; the ID side is put through an ID-portrait simulation (face
64-110 px, softened, lower contrast, JPEG, half greyscale). Subjects are split
into a calibration half (thresholds) and a report half (numbers). Embeddings
are saved to `embeddings.npz` so thresholds can be re-derived without
re-embedding.

    python ml/match_eval.py --root C:/TrueSelfData/raw/celeba-spoof/dataset --subjects 1500

Results (1500 CelebA-Spoof subjects; report half: 1,582 genuine, 2.5 M impostor pairs):

| ID side | EER | FNMR @ FMR 0.1% | Genuine auto-approved |
|---|---|---|---|
| ordinary photo | 4.6% | 5.4% | 94.6% |
| simulated ID portrait | 4.7% | 5.9% | 94.1% |
| 96 px face | 4.8% | 5.6% | 94.5% |
| 64 px face | 4.8% | 6.3% | 93.8% |
| 48 px face | 5.0% | 8.0% | 92.1% |
| 32 px face | 7.1% | 22.5% | 75.9% |

Thresholds (backend `config.py`): approve >= 0.211 (0.13% of held-out impostors
pass, 94% of genuine approved). The previous guesses (0.45 / 0.25) would have
referred about a third of genuine customers and auto-rejected some. ID
portraits narrower than 48 px are flagged as a capture-quality issue
(`MIN_ID_FACE_PX`).

**Reject threshold.** Calibrating it at FNMR 1% gave -0.024, which referred 70%
of impostors instead of rejecting them. Inspecting the lowest-scoring "genuine"
pairs (`embeddings.npz` stores image paths) showed they are almost all CelebA
labelling errors: two different people filed as one. Pairs at 0.05-0.20 are a
mix of such errors and real same-person pairs in hard conditions (extreme pose,
sunglasses, expression, tiny images). On the held-out half:

| Reject at | "Genuine" rejected | Impostors rejected / referred |
|---|---|---|
| -0.024 | 1.5% | 30% / 70% |
| **0.00 (chosen)** | **2.0%** (mostly label errors) | **45% / 55%** |
| 0.05 | 3.2% | 77% / 23% |
| 0.10 | 4.7% | 94% / 6% |

0.00 is used: cosine <= 0 means the faces are unrelated, and going higher
starts rejecting genuine customers, against the inclusion goal. Revisit with
real guided selfie / ID pairs, where genuine scores should be higher.
Caveats: the ID simulation is not a real Zimbabwean ID, and ArcFace's training
data may overlap with CelebA celebrities, flattering these numbers.

## Skin-tone fairness audit (RQ4)

`ml/skin_tone.py` estimates apparent skin tone with the **Individual
Typology Angle** (ITA) from CIELab cheek patches placed on the facial
landmarks (categories after Chardon et al. 1991 / Del Bino et al. 2006: very
light > 55 > light > 41 > intermediate > 28 > tan > 10 > brown > -30 > dark;
grouped as lighter / medium / darker). ITA is lighting-sensitive — an estimate,
not a label — and undefined on greyscale images. `ml/fairness.py` scores the
deployed models **at their deployed thresholds** per group, with 95% Wilson
intervals.

    python ml/skin_tone.py --manifest C:/TrueSelfData/ml-data-fit/pad_manifest.csv --datasets celebaspoof lccfasd --out C:/TrueSelfData/fairness/pad_test.csv
    python ml/fairness.py classifier --ckpt backend/weights/antispoof.pt --tones C:/TrueSelfData/fairness/pad_test.csv --data C:/TrueSelfData/ml-data-fit --out C:/TrueSelfData/fairness/antispoof
    python ml/fairness.py match --embeddings C:/TrueSelfData/reports/MATCH_celeba_v2/embeddings.npz --out C:/TrueSelfData/fairness/match

Genuine customers wrongly **auto-rejected**, by group (2026-09-27):

| Check | Lighter | Medium | Darker | Darkest ("dark") | Verdict |
|---|---|---|---|---|---|
| Deepfake (n genuine 3510 / 1977 / 1283) | 1.0% [0.7-1.4] | 0.9% [0.6-1.4] | 1.0% [0.6-1.7] | 1.2% [0.5-2.8] | fair |
| Face match (people 860 / 489 / 151) | 1.9% [1.4-2.7] | 1.4% [0.9-2.4] | 3.0% [1.6-5.6] | 0.0% (only 9 people) | trend, not significant |
| **Anti-spoofing** (n 7377 / 2026 / 618) | **0.7% [0.5-0.9]** | 0.7% [0.4-1.2] | **3.2% [2.1-4.9]** | **6.9% [3.7-12.6]** | **biased, ~4.5x** |

Attacks auto-approved and false matches do not differ meaningfully by group
(deepfake 0.8-1.2%, face match ~0.1% within-group). Skin tone of an attack is
that of the printed/displayed photo, so per-group attack rates are less
meaningful than the genuine-face rates.

**Interpretation.** The pattern follows the training data: the deepfake model,
trained on diverse FFHQ + OpenForensics faces (1,283 darker genuine faces in
its test set alone), is fair; the anti-spoofing model, trained on CelebA-Spoof
whose genuine faces are overwhelmingly lighter-skinned, wrongly rejects darker
genuine customers about 4.5x as often (9x for the darkest). Face matching
shows the same direction but the data has too few darker-skinned people
(151, of whom 9 "dark") to conclude.

**Not yet mitigated.** Per-group thresholds are ruled out (they would use
race at decision time). Planned data-side fixes, to be re-audited with the
same scripts: (1) skin-tone-balanced sampling when training the anti-spoofing
model; (2) adding diverse genuine faces (e.g. FFHQ / OpenForensics real faces)
as bona fide examples, checking APCER does not rise; (3) evaluating face
matching on a demographically balanced identity dataset (e.g. BFW, RFW) with
many more darker-skinned people.

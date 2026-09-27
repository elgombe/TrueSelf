# Explainability study protocol (RQ5)

**Research question 5:** Can Grad-CAM heatmaps and structured decision reports
make automated KYC decisions understandable and reviewable for compliance
officers, as judged by participants with a banking, finance or compliance
background?

## Design

Within-subjects comparison of two dashboard conditions:

| Condition | What the officer sees |
|---|---|
| **Full explanations** | Per-check scores against thresholds, plain-language reasons, capture-quality notes, head-movement frames, Grad-CAM heatmaps, printable audit report |
| **Decision only** | The selfie, the ID document and the system's decision (approve / refer / reject), nothing else |

Each participant reviews all 16 study cases: **block A** (8 cases) in one
condition and **block B** (8 cases) in the other. Counterbalance the order:

| Participant | Block A | Block B |
|---|---|---|
| P01, P03, P05, ... | Full explanations | Decision only |
| P02, P04, P06, ... | Decision only | Full explanations |

Both blocks contain every scenario (genuine, photo/screen spoof, AI-generated
face, face swap, face mismatch) and four cases the system referred. Reviews
are final (one decision per case record), so every participant gets **their
own copy** of the 16 cases: identical images, their own case references, in
their own shuffled order. The correct answers are in
`C:\TrueSelfData\study\ground_truth.csv`; never show that file to
participants.

**Participants:** at least **6** (the Wilcoxon test cannot reach p < 0.05 with
fewer); 8-12 is better. Record their background (role, years in banking /
finance / compliance) in the questionnaire, not their name.

## Measures

| Measure | Source |
|---|---|
| Decision accuracy (vs ground truth), attacks approved, genuine rejected | Dashboard reviews + `ground_truth.csv` |
| Time per case | Recorded automatically with each review |
| Confidence per case (1-5) | Participant sheet |
| Understanding, trust, usefulness of the explanations | Questionnaire (after each block and at the end) |
| Explanation quality | System Causability Scale (Holzinger et al., 2020), after the full-explanation block |
| Qualitative feedback | Open questions + observer notes |

## Before the sessions

1. Generate the cases once, listing every participant code (run from
   `backend/` with its virtual environment; run it only once, as re-running
   creates another full set):

       python ../ml/make_study_cases.py --participants P01 P02 P03 P04 P05 P06 --out C:/TrueSelfData/study

2. Create one **pseudonymous** officer account per participant whose **name is
   exactly the participant code**, so no participant names are stored and the
   analysis can match reviews to codes:

       cd backend
       flask --app run create-officer      # email p01@study.local, name P01, a password you hand over

3. Print for each participant: the information sheet and consent form
   (`information_and_consent.md`), **their** participant sheet
   (`C:\TrueSelfData\study\participant_sheet_P01.csv` etc., references only)
   and the questionnaire (`questionnaire.md`).
4. Run the backend and frontend; sign in once as each account to check it works.

## Session (about 45-60 minutes)

1. **Welcome and consent (5 min).** Go through the information sheet; collect
   the signed consent form. Remind them they can stop at any time.
2. **Briefing (5 min).** Explain: a bank's remote onboarding checks each
   customer's selfie against their ID; some cases were decided automatically
   and some were referred. Their task is to decide **approve** or **reject**
   for each case on the sheet and write a short note on why. Liveness shows
   "not run" on every study case because no head-movement video was
   recorded; tell them to ignore it. Do not say which condition is expected
   to help.
3. **Training case (5 min).** Walk through one case that is not in the study
   (any other case in the dashboard) in the condition of their first block.
4. **Block 1 (10-15 min).** Set the condition with the sidebar switch
   (**Study > Full explanations / Decision only**) *before* they start. They
   open each case by searching its reference on the Verifications page, decide,
   and write their confidence (1-5) on the sheet. The dashboard records their
   decision, note, condition and time automatically.
5. **Questionnaire part A** for that condition.
6. **Block 2 (10-15 min)** in the other condition, then **questionnaire
   part A** again.
7. **Final questionnaire (part B, part C) and short debrief (5-10 min).** Ask
   what helped, what confused them, what they would change. Take notes.

## After the sessions

1. Export the reviews: sidebar **Study > Export reviews (CSV)**.
2. Analyse:

       python ml/study_analysis.py --reviews trueself_reviews.csv --truth C:/TrueSelfData/study/ground_truth.csv

3. Enter the questionnaire scores and confidence ratings into a spreadsheet;
   compare conditions with paired tests (Wilcoxon signed-rank) and report
   medians. With a small sample, report effect sizes and describe the
   qualitative feedback; do not over-interpret p-values.
4. Deactivate the study accounts: `flask --app run deactivate-officer p01@study.local` (etc.).

## Ethics notes

- Study cases use public research datasets (CelebA-Spoof, 140k Real and Fake
  Faces, OpenForensics) under their licences and plainly marked specimen ID
  cards. **No participant biometrics are collected**; participants only view
  images.
- Collect only what is needed: pseudonymous account, background questions,
  answers. Store consent forms separately from the data.
- Obtain your department's ethics approval before running sessions, if required.

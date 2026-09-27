# TrueSelf

Explainable, deepfake-resistant identity verification for remote KYC onboarding.

- `backend/` — Flask API and verification pipeline (preprocess → liveness → deepfake → face match → decision → audit log)
- `frontend/` — Astro site: customer capture page (`/`) and compliance dashboard (`/dashboard`)

## Run

Backend (http://localhost:5000):

    cd backend
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python run.py

Frontend (http://localhost:4321):

    cd frontend
    npm install
    npm run dev

The frontend calls `/api` on its own origin and the dev server proxies it to Flask, which listens on localhost only.

### Officer accounts

The compliance dashboard (`/dashboard`) and every stored face image need a signed-in officer; the customer flow stays public. There is no sign-up page: create accounts on the server (the password is prompted for, 12+ characters):

    cd backend
    flask --app run create-officer
    flask --app run deactivate-officer someone@bank.example   # revoke access; past reviews keep their name

Sessions use an HttpOnly, SameSite=Lax cookie that expires after 8 hours; 5 wrong passwords lock an account for 5 minutes. Each review records which officer made it. For deployment set:

- `TRUESELF_SECRET_KEY`: a long random value (otherwise a dev key is generated in `backend/instance/`, which is git-ignored)
- `TRUESELF_SECURE_COOKIES=1` when served over HTTPS

### Testing on a phone

Phone browsers only allow the camera over HTTPS, so run the frontend with a self-signed certificate:

    cd frontend
    npm run dev:phone

Then, with the phone on the same Wi-Fi, open `https://<your PC's LAN IP>:4321` and accept the certificate warning. Windows Firewall must allow inbound TCP 4321; some public or campus Wi-Fi networks block device-to-device traffic entirely, in which case use a phone hotspot or an HTTPS tunnel.

## Status

- **Face detection + matching:** working, using insightface `buffalo_l` (SCRFD detector + ArcFace ResNet-50). The weights (~280 MB) download into `backend/weights/insightface/` the first time the pipeline runs. insightface's pretrained models are licensed for non-commercial research use only.
- **Liveness (active):** working. The server issues a random head-movement sequence (left / right / up); the browser guides the customer with MediaPipe Face Landmarker and auto-captures a frame per movement; the server re-checks every frame for direction, a single face and the same person (`backend/app/pipeline/active_liveness.py`). Challenges are one-time and expire after 3 minutes.
- **Deepfake detection:** implemented (`backend/app/pipeline/deepfake.py`) with Grad-CAM heatmaps; training and evaluation live in [`ml/`](ml/README.md). Until a trained checkpoint is placed at `backend/weights/deepfake.pt` the check reports "not available", so cases are referred to manual review.
- **Liveness (passive anti-spoofing):** stub in `backend/app/pipeline/models.py`; the active head-movement challenge covers liveness for now.

`npm install` in `frontend/` also copies MediaPipe's WASM runtime into `public/mediapipe/` and downloads the face landmarker model (~3.7 MB, from Google's MediaPipe model storage) so the customer's browser only loads them from this site.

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

The camera only works on `localhost` or HTTPS. To test from a phone, expose the frontend over HTTPS (e.g. a tunnel) and set `PUBLIC_API_URL` in `frontend/.env` and `CORS_ORIGINS` for the backend accordingly.

## Status

- **Face detection + matching:** working, using insightface `buffalo_l` (SCRFD detector + ArcFace ResNet-50). The weights (~280 MB) download into `backend/weights/insightface/` the first time the pipeline runs. insightface's pretrained models are licensed for non-commercial research use only.
- **Liveness and deepfake:** stubs in `backend/app/pipeline/models.py`. Until trained weights are added they report "not available", so cases are referred to manual review (a clear face mismatch is still rejected).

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

The model classes in `backend/app/pipeline/models.py` are stubs. Until trained weights are added, every check reports "not available" and every case is referred to manual review.

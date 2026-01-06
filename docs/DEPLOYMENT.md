# Full Stack Deployment Guide

This guide describes how to deploy the **Smart Defensive Equity Overlay** platform.

- **Frontend**: Deployed on **Vercel**.
- **Backend**: Deployed on **Render** (or Railway/Heroku).

---

## Part 1: Deploy Backend (Render)

The backend must be deployed first so we can give its URL to the frontend.

1.  **Create Account/Login**: Go to [render.com](https://render.com/).
2.  **New Web Service**: Click "New +" -> "Web Service".
3.  **Connect GitHub**: Select your repository (`RocketmanLXVII/RL-Trading-Agent`).
4.  **Configure Settings**:
    -   **Name**: `defensive-equity-backend` (or similar).
    -   **Root Directory**: `.` (leave empty or dot).
    -   **Environment**: `Python 3`.
    -   **Build Command**: `pip install -r requirements.txt`.
    -   **Start Command**: `uvicorn src.api.server:app --host 0.0.0.0 --port $PORT`.
5.  **Deploy**: Click "Create Web Service".
6.  **Wait**: Wait for the deployment to finish.
7.  **Copy URL**: Once live, copy the service URL (e.g., `https://defensive-equity-backend.onrender.com`).

---

## Part 2: Deploy Frontend (Vercel)

1.  **Create Account/Login**: Go to [vercel.com](https://vercel.com/).
2.  **Add New Project**: Click "Add New..." -> "Project".
3.  **Import Git Repository**: Select the same repository.
4.  **Configure Project**:
    -   **Framework Preset**: Vite (should detect auto).
    -   **Root Directory**: **IMPORTANT**: Click "Edit" and select `frontend`.
5.  **Environment Variables**:
    -   Expand "Environment Variables".
    -   Key: `VITE_API_URL`
    -   Value: *(Paste your Render Backend URL from Part 1)* (e.g., `https://defensive-equity-backend.onrender.com`)
        *   *Note: Do not add a trailing slash.*
6.  **Deploy**: Click "Deploy".

## Part 3: Verification

1.  Open your new Vercel App URL.
2.  Go to the "Simulation" tab.
3.  Run a "Standard" or "Stress Test" simulation.
4.  If it works, your full stack app is live!

---

## Troubleshooting

-   **Backend 500/Error**: Check Render logs. Ensure `models/best_risk_aware_agent.zip` exists in the repo and is successfully loaded.
-   **Frontend Connection Error**: Check the Vercel deployment variable `VITE_API_URL`. Inspect the browser console (Network tab) to see where the request is trying to go.
-   **CORS**: The backend is currently configured to allow all origins (`*`). This is fine for demo, but for production, update `src/api/server.py` to allow only your Vercel domain.

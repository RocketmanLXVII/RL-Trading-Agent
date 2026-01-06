# Running the Smart Defensive Equity Overlay Platform

This guide details how to start the full-stack application (FastAPI Backend + React Frontend).

## Prerequisites

- **Python 3.10+** (with virtual environment capability)
- **Node.js 18+** (and npm)

## Option 1: Quick Start (Recommended)

We have provided a unified startup script that handles everything for you.

1. Open your terminal in the project root:
   ```bash
   cd "/Users/sandeeppatel/RL Trading Agent"
   ```

2. Run the start script:
   ```bash
   ./start_all.sh
   ```

   **What this does:**
   - Starts the FastAPI backend on port **8000**.
   - Installs frontend dependencies (if missing).
   - Starts the Vite development server on port **5173**.
   - Outputs logs from both services to the same terminal.

3. Open your browser to: [http://localhost:5173](http://localhost:5173)

4. To stop the app, press `Ctrl+C` in the terminal.

---

## Option 2: Manual Startup

If you prefer to run services in separate terminals (useful for debugging):

### 1. Start the Backend

1. Open a terminal and navigate to the project root.
2. (Optional) Activate your virtual environment:
   ```bash
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the server:
   ```bash
   uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
   ```
   *You should see "Uvicorn running on http://0.0.0.0:8000"*

### 2. Start the Frontend

1. Open a **new** terminal tab/window.
2. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
3. Install dependencies:
   ```bash
   npm install
   ```
4. Start the dev server:
   ```bash
   npm run dev
   ```
   *You should see "Local: http://localhost:5173"*

## Troubleshooting

- **Port in use?**
  If you see an error about port 8000 or 5173 being in use, find and kill the existing process:
  ```bash
  lsof -i :8000
  kill -9 <PID>
  ```

- **Backend Connection Error?**
  If the frontend shows "Simulation failed", ensure the backend is running at `http://localhost:8000` and `GET /health` returns `{"status":"ok"}`.

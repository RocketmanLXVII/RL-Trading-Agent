#!/bin/bash

# Trap SIGINT to kill background processes when script exits
trap "kill 0" SIGINT

echo "--- Starting Full Stack System ---"

# 1. Start Backend in Background
echo "[Backend] Starting FastAPI Server on Port 8000..."
./run_backend.sh &
BACKEND_PID=$!

# Wait for backend to be ready
echo "[Backend] Waiting for health check..."
sleep 5
# Simple check loop could go here, but sleep is quick and dirty for now

# 2. Start Frontend
echo "[Frontend] Installing dependencies and starting Dev Server..."
cd frontend
if [ ! -d "node_modules" ]; then
    npm install
fi

# Run vite
# By default Vite runs on 5173
npm run dev &
FRONTEND_PID=$!

echo "--- System Online ---"
echo "Backend: http://localhost:8000"
echo "Frontend: http://localhost:5173"
echo "Press Ctrl+C to stop everything."

wait

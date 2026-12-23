#!/usr/bin/env bash

set -e
cd "$(dirname "$0")"

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    echo "Stopping TrafficSense AI..."
    [ -z "$BACKEND_PID" ] || kill "$BACKEND_PID" 2>/dev/null || true
    [ -z "$FRONTEND_PID" ] || kill "$FRONTEND_PID" 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "===================================="
echo "       TRAFFICSENSE AI"
echo "===================================="

source .venv/bin/activate

if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "Backend already running."
else
    python -m uvicorn backend.main:app \
        --host 127.0.0.1 --port 8000 &
    BACKEND_PID=$!
fi

if curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
    echo "Frontend already running."
else
    ./frontend/node_modules/.bin/vite \
        frontend --host 127.0.0.1 \
        --port 5173 --strictPort &
    FRONTEND_PID=$!
fi

for attempt in {1..30}; do
    if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1 &&
       curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
        echo "TrafficSense AI is ready."
        echo "Dashboard: http://127.0.0.1:5173/"
        xdg-open http://127.0.0.1:5173/ || true
        wait
        exit 0
    fi
    sleep 1
done

echo "Startup failed. Check server output."
exit 1

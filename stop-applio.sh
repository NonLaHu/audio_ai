#!/usr/bin/env bash

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Stopping all Applio and related background workers..."

# Find any processes running from this directory's venv or app.py
pids=$(pgrep -f "${DIR}/.venv/bin/python" || true)

if [ -z "$pids" ]; then
    echo "No running Applio processes found."
    exit 0
fi

echo "Terminating PIDs: $pids"
kill $pids 2>/dev/null || true
sleep 1

# Force kill any stubborn processes
remaining=$(pgrep -f "${DIR}/.venv/bin/python" || true)
if [ -n "$remaining" ]; then
    echo "Force killing remaining PIDs: $remaining"
    kill -9 $remaining 2>/dev/null || true
fi

echo "All Applio processes stopped and memory/VRAM freed."

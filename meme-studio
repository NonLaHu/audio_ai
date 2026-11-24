#!/usr/bin/env bash
# ==============================================================================
# Script: meme-studio
# Purpose: Start the Meme Audio Studio Web GUI & Backend Server
# Usage: ./meme-studio [--port 5050]
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PORT="${1:-5050}"
if [ "$1" = "--port" ] && [ -n "$2" ]; then
    PORT="$2"
    shift 2
fi

echo "================================================================================"
echo "  🚀 Starting Meme Audio Studio Web GUI..."
echo "  🌐 Local URL: http://localhost:${PORT}"
echo "  ⚡ Backend:   FastAPI + Uvicorn + RVC + Edge-TTS"
echo "  🎙️ Features:  In-Browser Mic Recording + Real-Time Voice Conversion"
echo "================================================================================"
echo ""

exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/meme_studio.py" --port "$PORT" "$@"

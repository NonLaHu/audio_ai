#!/usr/bin/env bash
# ==============================================================================
# Script: meme-studio.sh
# Purpose: Start the Meme Audio Studio Web GUI & Backend Server
# Usage: ./meme-studio.sh [--port 5050] [--ssl]
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/meme_studio.py" "$@"

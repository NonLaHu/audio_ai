#!/usr/bin/env bash
# ==============================================================================
# Script: meme
# Purpose: JSON-driven Meme & Dialogue Voice Generator
# Usage: ./meme <project.json> [options...]
#        ./meme --init
#        ./meme --list-models
#        ./meme --list-voices
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/meme.py" "$@"

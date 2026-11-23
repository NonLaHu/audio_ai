#!/usr/bin/env bash

# Change to script directory
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

printf "\033]0;Applio\007"

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
else
    echo "Virtual environment not found in $(pwd)/.venv"
    exit 1
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cleanup() {
    echo -e "\nShutting down Applio and cleaning up background processes..."
    trap - SIGINT SIGTERM EXIT
    # Terminate child processes and any lingering multiprocessing workers
    pkill -P $$ 2>/dev/null || true
    pkill -f "${DIR}/.venv/bin/python" 2>/dev/null || true
}

trap cleanup SIGINT SIGTERM EXIT

python app.py --open "$@"

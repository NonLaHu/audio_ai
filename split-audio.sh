#!/usr/bin/env bash
# ==============================================================================
# Script: split-audio.sh
# Purpose: Split song into Vocals and Instrumental stems using UVR5 / audio-separator
# Usage: ./split-audio.sh <path_to_audio_file> [output_directory] [model_name]
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check arguments
if [ -z "$1" ]; then
    echo "Usage: $0 <path_to_audio_file> [output_directory] [model_name]"
    echo ""
    echo "Examples:"
    echo "  $0 song.mp3"
    echo "  $0 \"assets/audios/my_song.wav\" assets/audios/ UVR-MDX-NET-Inst_HQ_3.onnx"
    exit 1
fi

INPUT_FILE="${1/#\~/$HOME}"
OUTPUT_DIR="${2:-assets/audios}"
OUTPUT_DIR="${OUTPUT_DIR/#\~/$HOME}"
MODEL_NAME="${3:-UVR-MDX-NET-Inst_HQ_3.onnx}"

if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: Input file '$INPUT_FILE' not found."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
mkdir -p "$SCRIPT_DIR/assets/uvr_models"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=========================================================="
echo "  Audio Separator (UVR5 Engine)"
echo "  Input File:  $INPUT_FILE"
echo "  Output Dir:  $OUTPUT_DIR"
echo "  Model:       $MODEL_NAME"
echo "=========================================================="

"$SCRIPT_DIR/.venv/bin/python" - <<EOF
import sys
import os
import time
import torch
from audio_separator.separator import Separator

input_file = "$INPUT_FILE"
output_dir = "$OUTPUT_DIR"
model_name = "$MODEL_NAME"
model_dir = os.path.join("$SCRIPT_DIR", "assets", "uvr_models")

start_time = time.time()
print(f"[*] Initializing separator...")
sep = Separator(
    model_file_dir=model_dir,
    output_dir=output_dir,
    output_format="WAV"
)

print(f"[*] Loading UVR model '{model_name}'...")
sep.load_model(model_name)

print(f"[*] Separating stems from '{input_file}'...")
outputs = sep.separate(input_file)
elapsed = time.time() - start_time

if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\n[+] Separation completed successfully in {:.1f}s!".format(elapsed))
for out in outputs:
    full = os.path.join(output_dir, out) if not os.path.isabs(out) else out
    print(f"  -> Generated: {full}")
EOF

echo "=========================================================="
echo "Done! The separated vocals are ready in '$OUTPUT_DIR'."
echo "=========================================================="

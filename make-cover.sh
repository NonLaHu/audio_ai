#!/usr/bin/env bash
# ==============================================================================
# Script: make-cover.sh
# Purpose: Generate full AI cover song in one command (Split -> Convert -> Mix)
# Usage: ./make-cover.sh <song_file> <model_name> [pitch_shift] [extra_args...]
#        ./make-cover.sh --list-models
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check for model listing commands
if [ "$1" = "--list-models" ] || [ "$1" = "-l" ] || [ "$1" = "--list" ] || [ "$1" = "list" ] || [ "$1" = "models" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --list-models
fi

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: $0 <song_file> <model_name> [pitch_shift] [additional_options...]"
    echo "       $0 --list-models"
    echo ""
    echo "Arguments:"
    echo "  song_file        Path to input song (supports '~/Music/...', relative, or assets/audios/)"
    echo "  model_name       Target character (fubuki, pekora, corpse, miku, or path)"
    echo "  pitch_shift      (Optional) Semitones: +12 (male->female), -12 (female->male). Default: 0"
    echo ""
    echo "Key Options:"
    echo "  -l, --list-models List all available character and separation models"
    echo "  --only-vocals    Only convert the vocals (Acapella output, skips mixing)"
    echo "  --influence      Target voice influence: low (0.35), mid (0.75), high (1.0)"
    echo "  --volume-envelope Vocal dynamics influence: low, mid, high"
    echo "  --inst-level     Instrumental volume level: low (-6dB), normal (0dB), high (+3dB)"
    echo "  --inst-low       Instrumental bass/lows EQ: low (-5dB cut), normal, high (+5dB boost)"
    echo "  --inst-high      Instrumental treble/highs EQ: low (-5dB cut), normal, high (+5dB boost)"
    echo "  --skip-separation Skip separation if stems were already extracted"
    echo ""
    echo "Examples:"
    echo "  # List all available models:"
    echo "  $0 --list-models"
    echo ""
    echo "  # Make a full cover:"
    echo "  $0 'song.mp3' pekora"
    echo "  $0 'song.mp3' fubuki +12"
    echo ""
    echo "  # Only convert vocals (Acapella mode):"
    echo "  $0 'song.mp3' miku +10 --only-vocals"
    echo ""
    # Print the live table of available models
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --list-models
fi

SONG="${1/#\~/$HOME}"
MODEL="$2"
PITCH="${3:-0}"
shift 3 2>/dev/null || shift $# 2>/dev/null

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" \
  --song "$SONG" \
  --model "$MODEL" \
  --pitch "$PITCH" \
  "$@"

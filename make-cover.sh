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

# Check for utility commands
if [ "$1" = "--list-models" ] || [ "$1" = "-l" ] || [ "$1" = "--list" ] || [ "$1" = "list" ] || [ "$1" = "models" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --list-models
fi

if [ "$1" = "--compress-all" ] || [ "$1" = "compress-all" ]; then
    shift
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --compress-all "$@"
fi

if [ "$1" = "--compress" ] || [ "$1" = "compress" ]; then
    shift
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --compress "$@"
fi

if [ "$1" = "--clean-all-stems" ] || [ "$1" = "clean-stems" ] || [ "$1" = "--clean-stems" ] && [ -z "$2" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --clean-all-stems
fi

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: $0 <song_file> <model_name> [pitch_shift] [additional_options...]"
    echo "       $0 -url \"<url>\" <model_name> [pitch_shift] [additional_options...]"
    echo "       $0 --list-models"
    echo "       $0 --compress-all [--quality standard|compact|128k]"
    echo "       $0 --compress <file> [--quality standard|compact|128k]"
    echo "       $0 --clean-all-stems"
    echo ""
    echo "Arguments:"
    echo "  song_file        Path to input song (supports '~/Music/...', relative, or assets/audios/)"
    echo "  -url \"<url>\"     Download audio silently into ~/Music as MP3 (via ytdm) and make cover"
    echo "  model_name       Target character (fubuki, pekora, corpse, miku, ayatsuji, or path)"
    echo "  pitch_shift      (Optional) Semitones: +12 (male->female), -12 (female->male). Default: 0"
    echo ""
    echo "Compression & Storage Options:"
    echo "  -b, --quality    Compression preset: 'standard' (~190k VBR, ~50% smaller, default),"
    echo "                   'compact' (~150k VBR, ~60% smaller), '128k', '192k', or 'high'/'320k'"
    echo "  --clean-stems    Delete intermediate uncompressed WAV stems after cover is exported (~140MB/song)"
    echo "  --compress-all   Batch recompress all existing MP3s in assets/audios/"
    echo "  --clean-all-stems Clean all leftover intermediate WAV stems in assets/audios/ (saves 1+ GB)"
    echo ""
    echo "Key Musical Options:"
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
    echo "  # Make full cover (automatically compressed with LAME VBR ~6MB and clean WAV stems):"
    echo "  $0 'song.mp3' pekora +0 --clean-stems"
    echo "  $0 'song.mp3' fubuki +12 --quality compact --clean-stems"
    echo "  $0 -url 'https://www.youtube.com/watch?v=...' ayatsuji +0 --clean-stems"
    echo ""
    echo "  # Recompress all existing covers:"
    echo "  $0 --compress-all"
    echo ""
    echo "  # Free disk space (clean 1+ GB intermediate stems):"
    echo "  $0 --clean-all-stems"
    echo ""
    # Print the live table of available models
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" --list-models
fi

URL=""
SONG=""
if [ "$1" = "-url" ] || [ "$1" = "--url" ]; then
    URL="$2"
    shift 2 2>/dev/null || { echo "Error: -url requires a URL argument." >&2; exit 1; }
elif [[ "$1" == -url=* ]]; then
    URL="${1#-url=}"
    shift 1
elif [[ "$1" == --url=* ]]; then
    URL="${1#--url=}"
    shift 1
else
    SONG="${1/#\~/$HOME}"
    shift 1
fi

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
    echo "Error: model_name is required." >&2
    exit 1
fi
shift 1

PITCH="0"
if [[ "${1:-}" =~ ^[+-]?[0-9]+$ ]]; then
    PITCH="$1"
    shift 1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -n "$URL" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" \
      --url "$URL" \
      --model "$MODEL" \
      --pitch "$PITCH" \
      "$@"
else
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/make_cover.py" \
      --song "$SONG" \
      --model "$MODEL" \
      --pitch "$PITCH" \
      "$@"
fi

#!/usr/bin/env python3
"""
make_cover.py - Automated AI Cover Song Generator

Pipeline:
1. Distinguishes and separates original song into isolated Vocals and Instrumental stems (via UVR5 MDX-Net).
2. Applies RVC Voice Conversion to the Vocals stem using a chosen character model.
   - Supports voice influence / index rate (timbre/accent matching: low, mid, high).
   - Supports volume envelope dynamic influence (low, mid, high).
   - Supports outputting only the converted vocals (--only-vocals / acapella mode).
3. Mixes and balances the converted Vocals with the Instrumental:
   - Instrumental volume levels: low (-6dB), mid/normal (0dB), high (+3dB).
   - Instrumental EQ: bass/lows (low, normal, high), treble/highs (low, normal, high).
4. MP3 Compression & Disk Space Optimization:
   - Default: LAME VBR V2 (~190 kbps, Joint Stereo, ~50% size reduction with perceptual transparency).
   - Compact: LAME VBR V4 (~150 kbps, ~60% size reduction).
   - High: 320 kbps CBR (original uncompressed format).
   - Recompress existing files: --compress-all or --compress <file>
   - Clean heavy WAV stems: --clean-stems or --clean-all-stems

Usage:
    # List all available models:
    python make_cover.py --list-models

    # Full cover song (automatically compressed to ~6MB with LAME VBR):
    python make_cover.py -s "song.mp3" -m pekora
    python make_cover.py -s "song.mp3" -m fubuki -p 12

    # High compression (~5MB compact mode) and clean heavy intermediate WAV stems:
    python make_cover.py -s "song.mp3" -m miku --quality compact --clean-stems

    # Recompress all existing covers in assets/audios/:
    python make_cover.py --compress-all

    # Clean all intermediate WAV files in assets/audios/ (saves 1+ GB):
    python make_cover.py --clean-all-stems

    # Only convert vocals (acapella, no instrumental mix):
    python make_cover.py -s "song.mp3" -m miku --only-vocals

    # Instrumental low (quiet backing track, vocals prominent) with high voice influence:
    python make_cover.py -s "song.mp3" -m miku --inst-level low --influence high

    # Instrumental with low bass cut and high treble boost:
    python make_cover.py -s "song.mp3" -m pekora --inst-low low --inst-high high
"""

import os
import sys
import argparse
import subprocess
import time
import json
import torch
from pathlib import Path

# Set up project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "assets", "audios")
UVR_MODELS_DIR = os.path.join(PROJECT_ROOT, "assets", "uvr_models")


def get_available_models():
    """Returns a list of dicts describing all available models in logs/."""
    models = []
    if os.path.isdir(LOGS_DIR):
        for root, dirs, files in os.walk(LOGS_DIR):
            for f in files:
                if (
                    f.endswith(".pth")
                    and not f.startswith("G_")
                    and not f.startswith("D_")
                ):
                    full_pth = os.path.join(root, f)
                    model_name = os.path.splitext(f)[0]
                    folder_name = os.path.basename(root)
                    index_file = None
                    for idx in os.listdir(root):
                        if idx.endswith(".index") and "trained" not in idx:
                            index_file = idx
                            break
                    size_mb = os.path.getsize(full_pth) / (1024 * 1024)
                    models.append(
                        {
                            "name": model_name,
                            "folder": folder_name,
                            "pth_path": full_pth,
                            "size_mb": size_mb,
                            "has_index": index_file is not None,
                            "index_file": index_file or "(None)",
                        }
                    )
    models.sort(key=lambda x: x["name"].lower())
    return models


def print_available_models():
    """Prints a formatted table of all available character and separation models."""
    models = get_available_models()
    print("=" * 82)
    print("  AVAILABLE VOICE MODELS (RVC)")
    print("=" * 82)
    if not models:
        print("  No models found in logs/ directory.")
    else:
        print(f"  {'#':<3} {'Model Name / Alias':<34} {'Size':<10} {'Index File':<28}")
        print("  " + "-" * 78)
        for i, m in enumerate(models, 1):
            name_disp = m["name"]
            if len(name_disp) > 33:
                name_disp = name_disp[:30] + "..."
            idx_disp = m["index_file"]
            if len(idx_disp) > 27:
                idx_disp = idx_disp[:24] + "..."
            print(f"  {i:<3} {name_disp:<34} {m['size_mb']:>5.1f} MB   {idx_disp:<28}")

    # Also list available UVR separation models
    sep_models = []
    if os.path.isdir(UVR_MODELS_DIR):
        for f in sorted(os.listdir(UVR_MODELS_DIR)):
            if f.endswith((".onnx", ".ckpt", ".pth")):
                sz = os.path.getsize(os.path.join(UVR_MODELS_DIR, f)) / (1024 * 1024)
                desc = (
                    "(Default: Best Vocals & Instrumental)"
                    if "Inst_HQ" in f
                    else "(Specialized Acapella Vocal Isolation)" if "Kim" in f else ""
                )
                sep_models.append((f, sz, desc))

    if sep_models:
        print("\n  AVAILABLE AUDIO SEPARATION MODELS (UVR5)")
        print("  " + "-" * 78)
        for i, (sm, sz, desc) in enumerate(sep_models, 1):
            print(f"  {i:<3} {sm:<34} {sz:>5.1f} MB   {desc}")
    print("=" * 82)
    print("  Usage Examples:")
    print('    ./make-cover.sh "song.mp3" pekora')
    print('    ./make-cover.sh "song.mp3" fubuki +12')
    print('    ./make-cover.sh "song.mp3" corpse -12')
    print("=" * 82)


def parse_level_or_db(val, default_db: float, presets: dict) -> float:
    """Parses a preset string ('low', 'mid', 'high') or a numeric float dB value."""
    if val is None:
        return default_db
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).lower().strip()
    if s in presets:
        return presets[s]
    try:
        return float(s)
    except ValueError:
        return default_db


def parse_influence_rate(val, default_val: float = 0.75) -> float:
    """Parses influence rate ('low' -> 0.35, 'mid' -> 0.75, 'high' -> 1.0, or float 0.0-1.0)."""
    if val is None:
        return default_val
    if isinstance(val, (int, float)):
        return max(0.0, min(1.0, float(val)))
    s = str(val).lower().strip()
    presets = {
        "low": 0.35,
        "light": 0.35,
        "mid": 0.75,
        "normal": 0.75,
        "medium": 0.75,
        "high": 1.0,
        "max": 1.0,
    }
    if s in presets:
        return presets[s]
    try:
        f = float(s)
        return max(0.0, min(1.0, f))
    except ValueError:
        return default_val


def parse_volume_envelope(val, default_val: float = 1.0) -> float:
    """Parses volume dynamics envelope ('low' -> 0.25, 'mid' -> 0.65, 'high' -> 1.0, or float 0.0-1.0)."""
    if val is None:
        return default_val
    if isinstance(val, (int, float)):
        return max(0.0, min(1.0, float(val)))
    s = str(val).lower().strip()
    presets = {
        "low": 0.25,
        "soft": 0.25,
        "mid": 0.65,
        "normal": 0.65,
        "high": 1.0,
        "full": 1.0,
    }
    if s in presets:
        return presets[s]
    try:
        f = float(s)
        return max(0.0, min(1.0, f))
    except ValueError:
        return default_val


def resolve_model(query: str):
    """
    Finds .pth and corresponding .index file given a model name or path.
    Supports shorthand: 'fubuki', 'pekora', 'corpse', 'miku', 'teto', or directory names.
    """
    clean_query = os.path.expanduser(os.path.expandvars(query.strip("'\"")))
    pth_path = None
    index_path = ""

    # Direct file path
    if os.path.isfile(clean_query) and clean_query.endswith(".pth"):
        pth_path = os.path.abspath(clean_query)
        base_dir = os.path.dirname(pth_path)
        for f in os.listdir(base_dir):
            if f.endswith(".index") and "trained" not in f:
                index_path = os.path.join(base_dir, f)
                break
        return pth_path, index_path

    # Search in logs directory
    query_lower = clean_query.lower().strip()
    available_models = []

    if os.path.isdir(LOGS_DIR):
        for root, dirs, files in os.walk(LOGS_DIR):
            for f in files:
                if (
                    f.endswith(".pth")
                    and not f.startswith("G_")
                    and not f.startswith("D_")
                ):
                    full_pth = os.path.join(root, f)
                    available_models.append((f, root, full_pth))

    # Match exact or partial name
    matched = None
    for fname, folder, full_pth in available_models:
        folder_name = os.path.basename(folder).lower()
        file_stem = os.path.splitext(fname)[0].lower()
        if (
            query_lower == folder_name
            or query_lower == file_stem
            or query_lower in folder_name
            or query_lower in file_stem
        ):
            matched = (fname, folder, full_pth)
            break

    if not matched:
        model_names = [os.path.basename(f[1]) for f in available_models]
        raise ValueError(
            f"Could not find model matching '{query}'.\n"
            f"Available models in logs/: {', '.join(sorted(set(model_names)))}"
        )

    fname, folder, pth_path = matched
    # Find matching .index in the same folder
    for f in os.listdir(folder):
        if f.endswith(".index") and "trained" not in f:
            index_path = os.path.join(folder, f)
            break

    return pth_path, index_path


def resolve_audio_file(song_input: str):
    """Resolves audio file path either directly or inside assets/audios/."""
    clean_input = os.path.expanduser(os.path.expandvars(song_input.strip("'\"")))
    if os.path.isfile(clean_input):
        return os.path.abspath(clean_input)

    in_audio_dir = os.path.join(AUDIO_DIR, clean_input)
    if os.path.isfile(in_audio_dir):
        return in_audio_dir

    # Search case-insensitively in assets/audios/
    if os.path.isdir(AUDIO_DIR):
        for f in os.listdir(AUDIO_DIR):
            if clean_input.lower() in f.lower() and os.path.isfile(
                os.path.join(AUDIO_DIR, f)
            ):
                return os.path.join(AUDIO_DIR, f)

    raise FileNotFoundError(
        f"Audio file '{song_input}' not found directly or in assets/audios/."
    )


def download_audio_ytdm(url: str, dest_dir: str = None) -> str:
    """Download audio silently as MP3 into ~/Music using ytdm (yt-dlp + firefox cookies)."""
    music_dir = os.path.abspath(os.path.expanduser(dest_dir or "~/Music"))
    os.makedirs(music_dir, exist_ok=True)
    cmd = [
        "yt-dlp",
        "--cookies-from-browser",
        "firefox",
        "--no-playlist",
        "-x",
        "--audio-format",
        "mp3",
        "--quiet",
        "--no-warnings",
        "--no-progress",
        "--no-simulate",
        "-P",
        music_dir,
        "--print",
        "after_move:filepath",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"ytdm download failed for '{url}': {err_msg}")

    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(
            f"ytdm finished without returning downloaded filepath for '{url}'."
        )
    downloaded_path = lines[-1]
    if not os.path.isfile(downloaded_path):
        raise FileNotFoundError(f"Downloaded MP3 not found at '{downloaded_path}'.")
    return os.path.abspath(downloaded_path)


def separate_audio_subprocess(input_path: str, output_dir: str, model_name: str):
    """
    Runs audio separation in an isolated subprocess to guarantee 100% VRAM release
    upon completion (preventing ONNX Runtime / PyTorch CUDA memory conflicts).
    """
    python_exe = sys.executable
    code = f"""
import sys, os, json
from audio_separator.separator import Separator

sep = Separator(
    model_file_dir={json.dumps(UVR_MODELS_DIR)},
    output_dir={json.dumps(output_dir)},
    output_format="WAV"
)
sep.load_model({json.dumps(model_name)})
outputs = sep.separate({json.dumps(input_path)})
print("__OUTPUTS_START__")
print(json.dumps(outputs))
print("__OUTPUTS_END__")
"""
    result = subprocess.run([python_exe, "-c", code], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Audio separation failed:\n{result.stderr}\n{result.stdout}"
        )

    stdout = result.stdout
    if "__OUTPUTS_START__" not in stdout or "__OUTPUTS_END__" not in stdout:
        raise RuntimeError(f"Unexpected separation output:\n{stdout}")

    json_str = stdout.split("__OUTPUTS_START__")[1].split("__OUTPUTS_END__")[0].strip()
    output_files = json.loads(json_str)

    vocals_file = None
    inst_file = None

    for fname in output_files:
        full = os.path.join(output_dir, fname) if not os.path.isabs(fname) else fname
        lower = fname.lower()
        if "vocal" in lower:
            vocals_file = full
        elif "inst" in lower or "karaoke" in lower:
            inst_file = full

    if not vocals_file and len(output_files) >= 1:
        vocals_file = os.path.join(output_dir, output_files[0])
    if not inst_file and len(output_files) >= 2:
        inst_file = os.path.join(output_dir, output_files[1])

    return vocals_file, inst_file


def convert_voice(
    vocals_input: str,
    vocals_output: str,
    pth_path: str,
    index_path: str,
    pitch: int,
    f0_method: str,
    index_rate: float,
    volume_envelope: float = 1.0,
):
    """Runs RVC voice conversion on the isolated vocal track."""
    from rvc.infer.infer import VoiceConverter

    vc = VoiceConverter()
    vc.convert_audio(
        audio_input_path=vocals_input,
        audio_output_path=vocals_output,
        model_path=pth_path,
        index_path=index_path if index_path else "",
        pitch=pitch,
        f0_method=f0_method,
        index_rate=index_rate,
        volume_envelope=volume_envelope,
        protect=0.33,
        export_format="WAV",
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def apply_audio_eq(
    audio_path: str, bass_db: float = 0.0, treble_db: float = 0.0
) -> str:
    """Applies bass and treble shelf EQ via ffmpeg."""
    if abs(bass_db) < 0.1 and abs(treble_db) < 0.1:
        return audio_path

    filters = []
    if abs(bass_db) >= 0.1:
        filters.append(f"bass=g={bass_db:+.1f}")
    if abs(treble_db) >= 0.1:
        filters.append(f"treble=g={treble_db:+.1f}")

    out_path = (
        audio_path.rsplit(".", 1)[0] + f"_eq_b{bass_db:+.1f}_t{treble_db:+.1f}.wav"
    )
    cmd = ["ffmpeg", "-y", "-i", audio_path, "-af", ",".join(filters), out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(
            f"Warning: EQ filter failed ({res.stderr.strip()}), using original instrumental."
        )
        return audio_path
    return out_path


def export_audio(
    segment,
    output_path: str,
    export_format: str = "mp3",
    bitrate: str = "standard",
):
    """
    Exports AudioSegment to target file with optimized compression.
    Supports MP3 VBR presets:
      - 'standard' / 'normal' / 'v2' (Default: LAME VBR V2, ~190 kbps, Joint Stereo, ~50% size reduction)
      - 'compact' / 'small' / 'v4' (LAME VBR V4, ~150 kbps, ~60% size reduction)
      - 'high' / '320k' (CBR 320 kbps uncompressed maximum)
      - Numeric bitrates ('128k', '192k', '256k') or VBR levels ('v0', 'v2', 'v4').
    """
    fmt = export_format.lower().strip()
    if fmt == "mp3":
        b = str(bitrate).lower().strip()
        if b in ("high", "max", "320k", "320"):
            segment.export(output_path, format="mp3", bitrate="320k")
        elif b in ("compact", "small", "v4", "compressed"):
            segment.export(
                output_path,
                format="mp3",
                parameters=["-q:a", "4", "-joint_stereo", "1"],
            )
        elif b in ("128k", "128"):
            segment.export(output_path, format="mp3", bitrate="128k")
        elif b in ("192k", "192"):
            segment.export(output_path, format="mp3", bitrate="192k")
        elif b in ("256k", "256"):
            segment.export(output_path, format="mp3", bitrate="256k")
        elif b.startswith("v") and b[1:].isdigit():
            segment.export(
                output_path,
                format="mp3",
                parameters=["-q:a", b[1:], "-joint_stereo", "1"],
            )
        elif b.endswith("k") and b[:-1].isdigit():
            segment.export(output_path, format="mp3", bitrate=b)
        else:
            # Default: 'standard' / 'normal' / 'vbr' / 'v2' -> LAME VBR V2 (~190 kbps)
            segment.export(
                output_path,
                format="mp3",
                parameters=["-q:a", "2", "-joint_stereo", "1"],
            )
    else:
        segment.export(output_path, format=fmt)


def compress_mp3_file(
    filepath: str, quality: str = "standard", backup: bool = False
) -> tuple[float, float]:
    """
    Compresses an audio file to MP3 using LAME VBR / CBR via FFmpeg.
    Returns (orig_size_mb, new_size_mb).
    """
    clean_path = resolve_audio_file(filepath)
    orig_size = os.path.getsize(clean_path)
    tmp_out = clean_path + ".compressed.mp3"

    q = str(quality).lower().strip()
    if q in ("high", "max", "320k", "320"):
        enc_args = ["-codec:a", "libmp3lame", "-b:a", "320k"]
    elif q in ("compact", "small", "v4", "compressed"):
        enc_args = ["-codec:a", "libmp3lame", "-q:a", "4", "-joint_stereo", "1"]
    elif q in ("128k", "128"):
        enc_args = ["-codec:a", "libmp3lame", "-b:a", "128k"]
    elif q in ("192k", "192"):
        enc_args = ["-codec:a", "libmp3lame", "-b:a", "192k"]
    elif q in ("256k", "256"):
        enc_args = ["-codec:a", "libmp3lame", "-b:a", "256k"]
    elif q.startswith("v") and q[1:].isdigit():
        enc_args = ["-codec:a", "libmp3lame", "-q:a", q[1:], "-joint_stereo", "1"]
    elif q.endswith("k") and q[:-1].isdigit():
        enc_args = ["-codec:a", "libmp3lame", "-b:a", q]
    else:
        # Default: standard / normal / vbr -> LAME VBR V2
        enc_args = ["-codec:a", "libmp3lame", "-q:a", "2", "-joint_stereo", "1"]

    cmd = ["ffmpeg", "-y", "-i", clean_path] + enc_args + [tmp_out]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise RuntimeError(f"FFmpeg compression failed: {res.stderr}")

    new_size = os.path.getsize(tmp_out)
    if backup:
        bak_file = clean_path + ".bak"
        os.replace(clean_path, bak_file)
        os.replace(tmp_out, clean_path)
    else:
        os.replace(tmp_out, clean_path)

    return orig_size / (1024 * 1024), new_size / (1024 * 1024)


def compress_all_covers(target_dir: str = AUDIO_DIR, quality: str = "standard"):
    """Compresses all MP3 files in target_dir and reports total space saved."""
    if not os.path.isdir(target_dir):
        print(f"Directory {target_dir} does not exist.")
        return

    mp3_files = sorted([f for f in os.listdir(target_dir) if f.endswith(".mp3")])
    if not mp3_files:
        print(f"No MP3 files found in {target_dir}.")
        return

    print("=" * 72)
    print(f"  BATCH MP3 COMPRESSION (Target Quality: {quality.upper()})")
    print(f"  Method: LAME MP3 with Mid/Side Joint Stereo & Perceptual Coding")
    print(f"  Directory: {target_dir}")
    print("=" * 72)
    print(f"  {'Filename':<38} {'Original':<10} {'Compressed':<12} {'Saved':<10}")
    print("  " + "-" * 68)

    total_orig = 0.0
    total_new = 0.0

    for fname in mp3_files:
        fpath = os.path.join(target_dir, fname)
        try:
            orig_mb, new_mb = compress_mp3_file(fpath, quality=quality)
            total_orig += orig_mb
            total_new += new_mb
            saved_pct = (1.0 - (new_mb / orig_mb)) * 100.0 if orig_mb > 0 else 0
            disp_name = fname if len(fname) <= 37 else fname[:34] + "..."
            print(
                f"  {disp_name:<38} {orig_mb:>5.2f} MB   {new_mb:>5.2f} MB   -{saved_pct:>4.1f}%"
            )
        except Exception as e:
            print(f"  {fname:<38} ERROR: {e}")

    total_saved = total_orig - total_new
    saved_pct_total = (total_saved / total_orig) * 100.0 if total_orig > 0 else 0
    print("=" * 72)
    print(f"  Original Total Size:   {total_orig:>6.2f} MB")
    print(f"  Compressed Total Size: {total_new:>6.2f} MB")
    print(f"  Total Disk Space Saved:{total_saved:>6.2f} MB (-{saved_pct_total:.1f}%)")
    print("=" * 72)


def clean_all_stems(target_dir: str = AUDIO_DIR):
    """Scans and removes intermediate *(Vocals)*.wav and *(Instrumental)*.wav files in target_dir."""
    if not os.path.isdir(target_dir):
        print(f"Directory {target_dir} does not exist.")
        return

    wav_stems = []
    for f in os.listdir(target_dir):
        if f.endswith(".wav") and (
            "(Vocals)" in f or "(Instrumental)" in f or "_Vocals_" in f
        ):
            wav_stems.append(os.path.join(target_dir, f))

    if not wav_stems:
        print(f"No intermediate WAV stem files found in {target_dir}.")
        return

    total_bytes = sum(os.path.getsize(p) for p in wav_stems)
    total_mb = total_bytes / (1024 * 1024)

    print("=" * 72)
    print(f"  CLEAN INTERMEDIATE WAV STEMS")
    print(
        f"  Found {len(wav_stems)} stem files totaling {total_mb:.1f} MB ({total_mb/1024:.2f} GB)"
    )
    print("=" * 72)
    for p in sorted(wav_stems):
        sz = os.path.getsize(p) / (1024 * 1024)
        print(f"  [-] Deleting {os.path.basename(p)} ({sz:.1f} MB)")
        try:
            os.remove(p)
        except OSError as e:
            print(f"      Error: {e}")
    print("=" * 72)
    print(f"  [+] Successfully freed {total_mb:.1f} MB ({total_mb/1024:.2f} GB)!")
    print("=" * 72)


def mix_audio(
    converted_vocals_path: str,
    instrumental_path: str,
    final_output_path: str,
    vocal_gain_db: float = 1.0,
    inst_gain_db: float = 0.0,
    inst_bass_db: float = 0.0,
    inst_treble_db: float = 0.0,
    export_format: str = "mp3",
    bitrate: str = "standard",
):
    """
    Mixes the converted vocals and original instrumental into a single master audio track.
    Applies volume gain adjustments, EQ filtering, and aligns sample rates.
    """
    from pydub import AudioSegment

    # Apply EQ to instrumental if requested
    filtered_inst_path = apply_audio_eq(
        instrumental_path, bass_db=inst_bass_db, treble_db=inst_treble_db
    )

    vocals = AudioSegment.from_file(converted_vocals_path)
    instrumental = AudioSegment.from_file(filtered_inst_path)

    # Clean up temporary EQ file if created
    if filtered_inst_path != instrumental_path and os.path.isfile(filtered_inst_path):
        try:
            os.remove(filtered_inst_path)
        except OSError:
            pass

    # Apply volume gains
    if vocal_gain_db != 0.0:
        vocals = vocals + vocal_gain_db
    if inst_gain_db != 0.0:
        instrumental = instrumental + inst_gain_db

    # Standardize sample rate and channel count
    target_sample_rate = max(vocals.frame_rate, instrumental.frame_rate)
    target_channels = max(vocals.channels, instrumental.channels)

    vocals = vocals.set_frame_rate(target_sample_rate).set_channels(target_channels)
    instrumental = instrumental.set_frame_rate(target_sample_rate).set_channels(
        target_channels
    )

    # Prevent truncation: pad base to maximum length of either track
    total_duration = max(len(vocals), len(instrumental))
    master = AudioSegment.silent(duration=total_duration, frame_rate=target_sample_rate)
    master = master.overlay(instrumental).overlay(vocals)

    os.makedirs(os.path.dirname(final_output_path), exist_ok=True)
    export_audio(
        master, final_output_path, export_format=export_format, bitrate=bitrate
    )
    return final_output_path


def main():
    parser = argparse.ArgumentParser(
        description="AI Cover Song Pipeline: Separate Song -> Convert Vocals with RVC -> Combine with Instrumental",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List all available character models:
  python make_cover.py --list-models

  # 1. Standard AI Cover (Pekora):
  python make_cover.py -s "song.mp3" -m pekora

  # 2. ONLY Vocal Conversion (Acapella output, no instrumental mix):
  python make_cover.py -s "song.mp3" -m miku --only-vocals

  # 3. High Voice Influence with Instrumental Low (Quiet beat, vocal in spotlight):
  python make_cover.py -s "song.mp3" -m fubuki -p 12 --influence high --inst-level low

  # 4. Instrumental EQ shaping (Cut instrumental lows/bass, boost highs/treble):
  python make_cover.py -s "song.mp3" -m pekora --inst-low low --inst-high high

  # 5. Instrumental High (Loud/heavy backing beat):
  python make_cover.py -s "song.mp3" -m corpse -p -12 --inst-level high -vg 2.0
        """,
    )

    # Model Listing Option
    parser.add_argument(
        "-l",
        "--list-models",
        "--list",
        action="store_true",
        help="List all available character voice models and exit.",
    )

    parser.add_argument(
        "-s",
        "--song",
        default=None,
        help="Path to original song file (or filename in assets/audios/)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Download audio silently as MP3 into ~/Music via ytdm (yt-dlp) and make cover",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="RVC model name (e.g. 'fubuki', 'pekora', 'corpse', 'miku') or path to .pth",
    )
    parser.add_argument(
        "-p",
        "--pitch",
        type=int,
        default=0,
        help="Pitch shift in semitones (-24 to +24). Default: 0 (+12 for male->female, -12 for female->male)",
    )

    # Vocal / Model Influence
    parser.add_argument(
        "--only-vocals",
        "--vocal-only",
        "-vo",
        action="store_true",
        help="Only convert the vocals (Acapella output). Skips mixing with the instrumental.",
    )
    parser.add_argument(
        "--influence",
        "-inf",
        "--index-rate",
        dest="influence",
        default="0.75",
        help="Target voice timbre/accent influence: 'low' (0.35), 'mid'/'normal' (0.75), 'high' (1.0), or float 0.0-1.0. Default: 0.75",
    )
    parser.add_argument(
        "--volume-envelope",
        "-ve",
        default="1.0",
        help="Original vocal dynamics envelope influence: 'low' (0.25), 'mid' (0.65), 'high' (1.0), or float 0.0-1.0. Default: 1.0",
    )

    # Instrumental Level and Tone (Low, High, EQ)
    parser.add_argument(
        "--inst-level",
        "--inst-volume",
        default="normal",
        help="Instrumental volume level: 'low' (-6dB, vocals prominent), 'normal'/'mid' (0dB), 'high' (+3dB), or numeric dB (e.g. -4.0). Default: normal",
    )
    parser.add_argument(
        "--inst-low",
        "--inst-bass",
        dest="inst_low",
        default="normal",
        help="Instrumental low/bass EQ: 'low' (-5dB cut, removes mud so vocals pop), 'normal' (0dB flat), 'high' (+5dB boost), or numeric dB. Default: normal",
    )
    parser.add_argument(
        "--inst-high",
        "--inst-treble",
        dest="inst_high",
        default="normal",
        help="Instrumental high/treble EQ: 'low' (-5dB cut, softer cymbals), 'normal' (0dB flat), 'high' (+5dB boost, bright air), or numeric dB. Default: normal",
    )

    # Additional Controls
    parser.add_argument(
        "-vg",
        "--vocal-gain",
        type=float,
        default=1.0,
        help="Extra vocal volume gain in dB. Default: +1.0 dB",
    )
    parser.add_argument(
        "-ig",
        "--inst-gain",
        type=float,
        default=0.0,
        help="Extra instrumental gain in dB. Default: 0.0 dB",
    )
    parser.add_argument(
        "-f0",
        "--f0-method",
        default="rmvpe",
        choices=["rmvpe", "fcpe", "crepe"],
        help="Pitch extraction method. Default: rmvpe",
    )
    parser.add_argument(
        "--sep-model",
        default="UVR-MDX-NET-Inst_HQ_3.onnx",
        help="UVR separation model filename. Default: UVR-MDX-NET-Inst_HQ_3.onnx",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=AUDIO_DIR,
        help="Directory to save output files. Default: assets/audios/",
    )
    parser.add_argument(
        "--format",
        default="mp3",
        choices=["mp3", "wav", "flac"],
        help="Output format of the final cover song. Default: mp3",
    )
    parser.add_argument(
        "-b",
        "--bitrate",
        "--quality",
        default="standard",
        help="MP3 compression preset or bitrate: 'standard' (LAME VBR V2, ~190 kbps, ~50%% size reduction), 'compact' (LAME VBR V4, ~150 kbps, ~60%% size reduction), 'high'/'320k' (CBR 320 kbps), or explicit bitrate ('128k', '192k', '256k'). Default: standard",
    )
    parser.add_argument(
        "--clean-stems",
        action="store_true",
        help="Automatically delete intermediate heavy uncompressed WAV stems after cover creation to save disk space (~140MB/song).",
    )
    parser.add_argument(
        "--clean-all-stems",
        action="store_true",
        help="Clean all leftover intermediate WAV stem files in assets/audios/ and exit (frees 1+ GB).",
    )
    parser.add_argument(
        "--compress",
        nargs="?",
        const="",
        default=None,
        help="Compress an existing audio file using target quality (e.g. --compress path/to/song.mp3 --quality compact).",
    )
    parser.add_argument(
        "--compress-all",
        action="store_true",
        help="Compress all existing MP3 files in assets/audios/ using target quality and exit.",
    )
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip UVR separation if vocals and instrumental already exist in output folder",
    )

    # Normalize single-dash -url / -url=... into --url before argparse
    norm_argv = []
    for tok in sys.argv[1:]:
        if tok == "-url":
            norm_argv.append("--url")
        elif tok.startswith("-url="):
            norm_argv.append("--url=" + tok[5:])
        else:
            norm_argv.append(tok)
    args = parser.parse_args(norm_argv)

    # Handle model listing request
    if args.list_models:
        print_available_models()
        return

    # Handle batch cleanup of stems
    if args.clean_all_stems:
        clean_all_stems(args.output_dir)
        return

    # Handle batch compression of existing MP3s
    if args.compress_all:
        compress_all_covers(args.output_dir, quality=args.bitrate)
        return

    # Handle single file compression
    if args.compress is not None:
        target = args.compress if args.compress else args.song
        if not target:
            print(
                "Error: Please provide a file to compress with --compress <filepath>."
            )
            sys.exit(1)
        orig_mb, new_mb = compress_mp3_file(target, quality=args.bitrate)
        pct = (1.0 - (new_mb / orig_mb)) * 100.0 if orig_mb > 0 else 0
        print(
            f"[+] Compressed {target}: {orig_mb:.2f} MB -> {new_mb:.2f} MB (-{pct:.1f}%)"
        )
        return

    # Check required arguments
    if (not args.song and not args.url) or not args.model:
        parser.print_help()
        print("\n")
        print_available_models()
        sys.exit(1)

    # Parse influence rates
    index_rate = parse_influence_rate(args.influence, 0.75)
    volume_envelope = parse_volume_envelope(args.volume_envelope, 1.0)

    # Parse instrumental level & EQ
    inst_level_presets = {
        "low": -6.0,
        "quiet": -6.0,
        "mid": 0.0,
        "normal": 0.0,
        "medium": 0.0,
        "high": 3.0,
        "loud": 3.0,
    }
    inst_eq_presets = {
        "low": -5.0,
        "cut": -5.0,
        "mid": 0.0,
        "normal": 0.0,
        "high": 5.0,
        "boost": 5.0,
    }

    base_inst_gain = parse_level_or_db(args.inst_level, 0.0, inst_level_presets)
    total_inst_gain = base_inst_gain + args.inst_gain

    inst_bass_db = parse_level_or_db(args.inst_low, 0.0, inst_eq_presets)
    inst_treble_db = parse_level_or_db(args.inst_high, 0.0, inst_eq_presets)

    # 1. Resolve Model first (fail fast before any download)
    pth_path, index_path = resolve_model(args.model)
    model_name = Path(pth_path).stem

    # 2. Resolve Song Path (download silently into ~/Music via ytdm if --url is given)
    if args.url:
        print(f"[*] Downloading audio silently into ~/Music via ytdm...", flush=True)
        song_path = download_audio_ytdm(args.url)
    else:
        song_path = resolve_audio_file(args.song)
    song_stem = Path(song_path).stem
    print("=" * 65)
    print("  AI Cover Song Pipeline")
    print(f"  Input Song:     {song_path}")
    print(f"  Target Voice:   {model_name}")
    print(f"  Model File:     {pth_path}")
    print(f"  Index File:     {index_path if index_path else '(None)'}")
    print(f"  Pitch Shift:    {args.pitch:+d} semitones")
    print(f"  Voice Influence: {index_rate:.2f} ({args.influence})")
    print(f"  Volume Envelope: {volume_envelope:.2f} ({args.volume_envelope})")
    print(f"  Output Format:  {args.format.upper()} (bitrate/quality: {args.bitrate})")
    if args.clean_stems:
        print(
            f"  Stem Cleanup:   Enabled (deleting intermediate WAV stems after export)"
        )

    if args.only_vocals:
        print(f"  Output Mode:    ONLY VOCAL CONVERSION (Acapella)")
    else:
        print(f"  Inst Level:     {total_inst_gain:+0.1f} dB ({args.inst_level})")
        print(f"  Inst Lows/Bass: {inst_bass_db:+0.1f} dB ({args.inst_low})")
        print(f"  Inst Highs/Treble: {inst_treble_db:+0.1f} dB ({args.inst_high})")
        print(f"  Vocal Gain:     {args.vocal_gain:+0.1f} dB")
    print("=" * 65)

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    # Step 1: Separation
    print("\n[Step 1/3] Splitting song into Vocals and Instrumental (UVR5)...")
    expected_vocals = os.path.join(
        args.output_dir, f"{song_stem}_(Vocals)_{Path(args.sep_model).stem}.wav"
    )
    expected_inst = os.path.join(
        args.output_dir, f"{song_stem}_(Instrumental)_{Path(args.sep_model).stem}.wav"
    )

    if (
        args.skip_separation
        and os.path.isfile(expected_vocals)
        and os.path.isfile(expected_inst)
    ):
        print(f"  [*] Reusing existing stems (skip-separation enabled):")
        vocals_file = expected_vocals
        inst_file = expected_inst
    else:
        s_start = time.time()
        vocals_file, inst_file = separate_audio_subprocess(
            song_path, args.output_dir, args.sep_model
        )
        print(f"  [+] Separation completed in {time.time() - s_start:.1f}s")

    print(f"  -> Isolated Vocals:       {vocals_file}")
    print(f"  -> Isolated Instrumental: {inst_file}")

    # Step 2: Voice Conversion
    print(
        f"\n[Step 2/3] Converting Vocals to '{model_name}' (pitch={args.pitch:+d}, influence={index_rate:.2f})..."
    )
    c_start = time.time()
    converted_vocals = os.path.join(
        args.output_dir, f"{song_stem}_(Vocals)_{model_name}_p{args.pitch:+d}.wav"
    )
    convert_voice(
        vocals_input=vocals_file,
        vocals_output=converted_vocals,
        pth_path=pth_path,
        index_path=index_path,
        pitch=args.pitch,
        f0_method=args.f0_method,
        index_rate=index_rate,
        volume_envelope=volume_envelope,
    )
    print(f"  [+] Voice conversion completed in {time.time() - c_start:.1f}s")
    print(f"  -> Converted Vocals:      {converted_vocals}")

    # If user only wanted the vocal conversion:
    if args.only_vocals:
        final_vocal_file = os.path.join(
            args.output_dir, f"{song_stem}_VocalsOnly_{model_name}.{args.format}"
        )
        if args.format.lower() != "wav":
            from pydub import AudioSegment

            v_seg = AudioSegment.from_file(converted_vocals)
            export_audio(
                v_seg, final_vocal_file, export_format=args.format, bitrate=args.bitrate
            )
        else:
            final_vocal_file = converted_vocals

        total_time = time.time() - t0
        final_sz = os.path.getsize(final_vocal_file) / (1024 * 1024)
        print("\n" + "=" * 65)
        print(f"  ALL DONE! Converted Vocals Only (Acapella) in {total_time:.1f}s")
        print(f"  Acapella Vocal Track: {final_vocal_file} ({final_sz:.2f} MB)")
        print("=" * 65)

        if args.clean_stems:
            print("\n[*] Cleaning intermediate stem WAV files (--clean-stems)...")
            cleaned_bytes = 0
            stems_to_clean = [
                f
                for f in [converted_vocals, vocals_file, inst_file]
                if f and os.path.isfile(f) and f != final_vocal_file
            ]
            for s_file in stems_to_clean:
                try:
                    sz = os.path.getsize(s_file)
                    os.remove(s_file)
                    cleaned_bytes += sz
                    print(
                        f"  [-] Deleted: {os.path.basename(s_file)} ({sz / (1024*1024):.1f} MB)"
                    )
                except OSError as e:
                    print(f"  [!] Could not delete {s_file}: {e}")
            print(
                f"  [+] Cleaned {cleaned_bytes / (1024*1024):.1f} MB of intermediate audio stems."
            )
        return

    # Step 3: Mixing
    print(
        f"\n[Step 3/3] Mixing converted vocals + instrumental (inst_level={total_inst_gain:+0.1f}dB, bass={inst_bass_db:+0.1f}dB, treble={inst_treble_db:+0.1f}dB)..."
    )
    m_start = time.time()
    final_cover_file = os.path.join(
        args.output_dir, f"{song_stem}_Cover_{model_name}.{args.format}"
    )
    mix_audio(
        converted_vocals_path=converted_vocals,
        instrumental_path=inst_file,
        final_output_path=final_cover_file,
        vocal_gain_db=args.vocal_gain,
        inst_gain_db=total_inst_gain,
        inst_bass_db=inst_bass_db,
        inst_treble_db=inst_treble_db,
        export_format=args.format,
        bitrate=args.bitrate,
    )
    print(f"  [+] Mixing completed in {time.time() - m_start:.1f}s")

    total_time = time.time() - t0
    final_sz = os.path.getsize(final_cover_file) / (1024 * 1024)
    print("\n" + "=" * 65)
    print(f"  ALL DONE! Finished entire cover creation in {total_time:.1f}s")
    print(f"  Master Cover Song: {final_cover_file} ({final_sz:.2f} MB)")
    print("=" * 65)

    if args.clean_stems:
        print("\n[*] Cleaning intermediate stem WAV files (--clean-stems)...")
        cleaned_bytes = 0
        stems_to_clean = [
            f
            for f in [converted_vocals, vocals_file, inst_file]
            if f and os.path.isfile(f) and f != final_cover_file
        ]
        for s_file in stems_to_clean:
            try:
                sz = os.path.getsize(s_file)
                os.remove(s_file)
                cleaned_bytes += sz
                print(
                    f"  [-] Deleted: {os.path.basename(s_file)} ({sz / (1024*1024):.1f} MB)"
                )
            except OSError as e:
                print(f"  [!] Could not delete {s_file}: {e}")
        print(
            f"  [+] Cleaned {cleaned_bytes / (1024*1024):.1f} MB of intermediate audio stems."
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
meme.py - JSON-Based Dialogue & Meme Audio Generator

Pipeline:
1. Parses a JSON script containing characters and dialogue lines.
2. Synthesizes voice lines using Edge-TTS (with customizable voices, speed, pitch).
3. Converts synthesized lines into AI character voices using RVC models.
4. Applies line-level sound design (volume gains, audio filters like telephone/radio/reverb, sound effects).
5. Exports individual compressed MP3 files named <author>_<snippet>.mp3 inside the project folder.
6. Stitches all dialogue lines into a combined master track (<project_name>_full.mp3) with pauses and optional BGM.

Usage:
    python meme.py project.json
    ./meme project.json
    ./meme --init my_project.json
    ./meme --list-models
    ./meme --list-voices
    ./meme --example
"""

import os
import sys
import re
import time
import json
import shutil
import asyncio
import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import edge_tts
from pydub import AudioSegment

# Setup project root and environment
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "assets", "audios")
VOICES_FILE = os.path.join(PROJECT_ROOT, "rvc", "lib", "tools", "tts_voices.json")

# Character alias shortcuts to match models quickly
MODEL_ALIASES = {
    "miku": "HatsuneMikuOv2",
    "hatsunemiku": "HatsuneMikuOv2",
    "teto": "KasaneTeto",
    "kasaneteto": "KasaneTeto",
    "fubuki": "ShirakamiFubuki",
    "pekora": "pekora",
    "corpse": "CorpseHusband",
    "corpsehusband": "CorpseHusband",
    "mj": "MJTIIRehearsals",
    "rehearsal": "MJTIIRehearsals",
    "shampoo": "Shampoo",
    "me": "my-voice",
    "my-voice": "my-voice",
    "myvoice": "my-voice",
}

# Recommended Edge-TTS voices by language/style
POPULAR_VOICES = {
    "English (US) Female": "en-US-AnaNeural",
    "English (US) Female Soft": "en-US-JennyNeural",
    "English (US) Male Natural": "en-US-ChristopherNeural",
    "English (US) Male Casual": "en-US-GuyNeural",
    "English (US) Multilingual": "en-US-AvaMultilingualNeural",
    "Japanese Female Natural": "ja-JP-NanamiNeural",
    "Japanese Female Cute": "ja-JP-AoiNeural",
    "Japanese Male Natural": "ja-JP-KeitaNeural",
    "Spanish (Mexico) Female": "es-MX-DaliaNeural",
    "Spanish (Mexico) Male": "es-MX-JorgeNeural",
    "Chinese (Mandarin) Female": "zh-CN-XiaoxiaoNeural",
    "Korean Female": "ko-KR-SunHiNeural",
}

# Audio filter presets (ffmpeg filter chains)
FX_PRESETS = {
    "telephone": "highpass=f=300,lowpass=f=3400,volume=1.2",
    "phone": "highpass=f=300,lowpass=f=3400,volume=1.2",
    "radio": "highpass=f=400,lowpass=f=3200,volume=1.4",
    "walkie_talkie": "highpass=f=500,lowpass=f=2800,volume=1.5",
    "reverb": "aecho=0.8:0.88:60:0.4",
    "echo": "aecho=0.8:0.7:150:0.5",
    "bass_boost": "bass=g=8",
    "whisper": "highpass=f=1200,volume=1.3",
    "robot": "flanger=delay=10:depth=2:regen=0.5",
    "muffled": "lowpass=f=800,volume=1.2",
}


def is_japanese_text(text: str) -> bool:
    """Checks whether the text contains Japanese characters (Hiragana, Katakana, Kanji)."""
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", text))


def extract_snippet_slug(text: str, min_len: int = 5, max_len: int = 10) -> str:
    """
    Extracts 5 to 10 characters (or words) of clean text for the file slug.
    If the text has fewer characters (e.g. 'hi'), that is fine.
    Example: 'hello teto' -> 'hello'
             'hi teto'    -> 'hi_teto'
             'hi'         -> 'hi'
    """
    cleaned = re.sub(r"[^\w\s-]", "", text.strip()).strip()
    words = cleaned.split()
    if not words:
        return "line"

    # If first word alone has between min_len and max_len chars (e.g. 'hello' is 5)
    first_word = words[0]
    if len(first_word) >= min_len:
        return first_word[:max_len].lower()

    # If first word is shorter than min_len (e.g. 'hi' = 2 chars), join next words
    res = first_word
    for w in words[1:]:
        cand = f"{res}_{w}"
        if len(cand) <= max_len:
            res = cand
        elif len(res) < min_len:
            res = cand[:max_len]
            break
        else:
            break
    return res.rstrip("_").lower()


def resolve_model(query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Finds .pth and corresponding .index file given a model name or alias.
    Supports shorthand: 'miku', 'teto', 'fubuki', 'pekora', 'corpse', or directory names.
    Returns (pth_path, index_path). If query is None or 'none', returns (None, None).
    """
    if not query or query.lower() in ("none", "null", "false", ""):
        return None, None

    clean_query = os.path.expanduser(os.path.expandvars(query.strip("'\"")))
    query_lower = clean_query.lower().strip()

    # Check alias dictionary first
    if query_lower in MODEL_ALIASES:
        query_lower = MODEL_ALIASES[query_lower].lower()

    # Direct file path
    if os.path.isfile(clean_query) and clean_query.endswith(".pth"):
        pth_path = os.path.abspath(clean_query)
        base_dir = os.path.dirname(pth_path)
        index_path = ""
        for f in os.listdir(base_dir):
            if f.endswith(".index") and "trained" not in f:
                index_path = os.path.join(base_dir, f)
                break
        return pth_path, index_path

    # Search in logs directory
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
        available_names = sorted(set(os.path.basename(f[1]) for f in available_models))
        raise ValueError(
            f"Could not find model matching '{query}'.\n"
            f"Available models in logs/: {', '.join(available_names)}"
        )

    fname, folder, pth_path = matched
    index_path = ""
    for f in os.listdir(folder):
        if f.endswith(".index") and "trained" not in f:
            index_path = os.path.join(folder, f)
            break

    return pth_path, index_path


async def synthesize_edge_tts(
    text: str,
    voice: str,
    rate: str = "+0%",
    volume: str = "+0%",
    pitch: str = "+0Hz",
    output_path: str = "/tmp/tts.mp3",
):
    """Generates speech audio using Microsoft Edge TTS."""
    # Ensure rate format has % and sign
    if isinstance(rate, (int, float)):
        rate = f"{rate:+d}%"
    elif not rate.endswith("%"):
        rate = f"{rate}%"
    if not rate.startswith(("+", "-")):
        rate = f"+{rate}"

    # Ensure volume format has % and sign
    if isinstance(volume, (int, float)):
        volume = f"{volume:+d}%"
    elif not volume.endswith("%"):
        volume = f"{volume}%"
    if not volume.startswith(("+", "-")):
        volume = f"+{volume}"

    # Ensure pitch format
    if isinstance(pitch, (int, float)):
        pitch = f"{pitch:+d}Hz"
    elif not pitch.endswith("Hz"):
        pitch = f"{pitch}Hz"
    if not pitch.startswith(("+", "-")):
        pitch = f"+{pitch}"

    comm = edge_tts.Communicate(text, voice, rate=rate, volume=volume, pitch=pitch)
    await comm.save(output_path)


def apply_ffmpeg_fx(audio_path: str, fx_filter: str) -> str:
    """Applies an audio filter or preset to an audio file via ffmpeg."""
    filter_chain = FX_PRESETS.get(fx_filter.lower(), fx_filter)
    out_path = audio_path.rsplit(".", 1)[0] + "_fx.wav"
    cmd = ["ffmpeg", "-y", "-i", audio_path, "-af", filter_chain, out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"  [!] Warning: Filter '{fx_filter}' failed: {res.stderr.strip()}")
        return audio_path
    return out_path


def export_compressed_mp3(
    audio_seg: AudioSegment, output_path: str, quality: str = "standard"
):
    """Exports AudioSegment to MP3 with LAME VBR / CBR compression."""
    q = str(quality).lower().strip()
    if q in ("high", "max", "320k", "320"):
        audio_seg.export(output_path, format="mp3", bitrate="320k")
    elif q in ("compact", "small", "v4", "compressed"):
        audio_seg.export(
            output_path,
            format="mp3",
            parameters=["-q:a", "4", "-joint_stereo", "1"],
        )
    elif q in ("128k", "128"):
        audio_seg.export(output_path, format="mp3", bitrate="128k")
    elif q in ("192k", "192"):
        audio_seg.export(output_path, format="mp3", bitrate="192k")
    else:
        # Default: standard / normal -> LAME VBR V2 (~190 kbps, Joint Stereo)
        audio_seg.export(
            output_path,
            format="mp3",
            parameters=["-q:a", "2", "-joint_stereo", "1"],
        )


def print_available_models():
    """Prints a formatted table of all available character voice models."""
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
                    size_mb = os.path.getsize(full_pth) / (1024 * 1024)
                    models.append((model_name, folder_name, size_mb))
    models.sort(key=lambda x: x[0].lower())

    print("=" * 72)
    print("  AVAILABLE RVC VOICE MODELS")
    print("=" * 72)
    if not models:
        print("  No models found in logs/ directory.")
    else:
        print(f"  {'#':<3} {'Model Name / Alias':<36} {'Folder':<20} {'Size':<10}")
        print("  " + "-" * 68)
        for i, (m, folder, sz) in enumerate(models, 1):
            alias_hint = ""
            for a, target in MODEL_ALIASES.items():
                if target.lower() in m.lower():
                    alias_hint = f"({a})"
                    break
            name_disp = f"{m} {alias_hint}".strip()
            if len(name_disp) > 35:
                name_disp = name_disp[:32] + "..."
            print(f"  {i:<3} {name_disp:<36} {folder:<20} {sz:>5.1f} MB")
    print("=" * 72)


def print_recommended_voices():
    """Prints popular Edge-TTS voices."""
    print("=" * 72)
    print("  RECOMMENDED EDGE-TTS VOICES")
    print("=" * 72)
    print(f"  {'Style / Language':<32} {'Voice Identifier':<36}")
    print("  " + "-" * 68)
    for style, v_id in POPULAR_VOICES.items():
        print(f"  {style:<32} {v_id:<36}")
    print("=" * 72)
    print("  Note: You can use any Microsoft Edge TTS voice (e.g. ja-JP, en-US, etc.).")


def generate_example_project() -> dict:
    """Returns an annotated example project dictionary."""
    return {
        "project_name": "test",
        "output_dir": ".",
        "combine": True,
        "pause_between": 0.5,
        "quality": "standard",
        "naming": "snippet",
        "bgm": None,
        "bgm_volume": -18.0,
        "chars": [
            {
                "name": "miku",
                "model": "HatsuneMikuOv2",
                "pitch": 10,
                "tts_voice": "en-US-AnaNeural",
                "speed": "+0%",
                "influence": 0.75,
                "volume": 0.0,
            },
            {
                "name": "teto",
                "model": "KasaneTeto",
                "pitch": 5,
                "tts_voice": "en-US-JennyNeural",
                "speed": "+5%",
                "influence": 0.75,
                "volume": 0.0,
            },
        ],
        "script": [
            {
                "author": "miku",
                "script": "hello teto",
                "volume": 0.0,
                "pause_after": 0.5,
            },
            {
                "author": "teto",
                "script": "hello miku! what are we doing today?",
                "volume": 1.0,
                "pause_after": 0.5,
            },
            {
                "author": "miku",
                "script": "we are making memes with our voices!",
                "pitch": 12,
                "volume": 2.0,
                "pause_after": 0.4,
            },
            {
                "author": "teto",
                "script": "wait, is that really possible?",
                "speed": "+15%",
                "pause_after": 0.5,
            },
            {
                "author": "miku",
                "script": "yes! listen to how clear we sound right now!",
                "filter": "telephone",
                "pause_after": 0.5,
            },
        ],
    }


class MemePipeline:
    """Orchestrates Edge-TTS synthesis, RVC voice conversion, audio filtering, and project export."""

    def __init__(
        self,
        project_data: dict,
        force_numbered: bool = False,
        custom_quality: str = None,
    ):
        self.data = project_data
        self.force_numbered = force_numbered
        self.custom_quality = custom_quality

        # Project attributes
        self.project_name = (
            self.data.get("project_name")
            or self.data.get("projectName")
            or "meme_project"
        )
        self.output_base = self.data.get("output_dir", ".")
        self.combine = self.data.get("combine", True)
        self.pause_between = float(self.data.get("pause_between", 0.4))
        self.quality = custom_quality or self.data.get("quality", "standard")
        self.naming_mode = (
            "numbered" if force_numbered else self.data.get("naming", "snippet")
        )
        self.bgm_path = self.data.get("bgm")
        self.bgm_volume = float(self.data.get("bgm_volume", -18.0))
        self.clean_temp = self.data.get("clean_temp", True)

        # Output project folder
        self.project_dir = os.path.abspath(
            os.path.join(self.output_base, self.project_name)
        )
        os.makedirs(self.project_dir, exist_ok=True)

        # Parse character profiles
        self.chars: Dict[str, dict] = {}
        raw_chars = (
            self.data.get("chars")
            or self.data.get("characters")
            or self.data.get("actors")
            or []
        )
        for c in raw_chars:
            name = (c.get("name") or c.get("id") or "").lower().strip()
            if not name:
                continue
            self.chars[name] = c

        # Parse script lines
        self.script: List[dict] = (
            self.data.get("script")
            or self.data.get("lines")
            or self.data.get("dialogue")
            or []
        )
        if not self.script:
            raise ValueError("Project JSON contains no 'script' lines.")

        self.voice_converter = None

    def get_voice_converter(self):
        """Initializes and reuses VoiceConverter."""
        if self.voice_converter is None:
            from rvc.infer.infer import VoiceConverter

            self.voice_converter = VoiceConverter()
        return self.voice_converter

    def resolve_char_config(self, author_name: str, line_data: dict) -> dict:
        """Merges character default settings with line-level overrides."""
        author_key = author_name.lower().strip()
        char_cfg = self.chars.get(author_key, {})

        model_query = line_data.get("model", char_cfg.get("model", author_key))
        pitch = line_data.get("pitch", char_cfg.get("pitch", 0))
        speed = line_data.get(
            "speed",
            line_data.get(
                "rate", char_cfg.get("speed", char_cfg.get("tts_rate", "+0%"))
            ),
        )
        tts_pitch = line_data.get("tts_pitch", char_cfg.get("tts_pitch", "+0Hz"))
        tts_vol = line_data.get("tts_volume", char_cfg.get("tts_volume", "+0%"))
        volume = float(
            line_data.get("volume", line_data.get("gain", char_cfg.get("volume", 0.0)))
        )
        influence = float(
            line_data.get(
                "influence",
                line_data.get("index_rate", char_cfg.get("influence", 0.75)),
            )
        )
        vol_envelope = float(
            line_data.get("volume_envelope", char_cfg.get("volume_envelope", 1.0))
        )
        f0_method = line_data.get("f0_method", char_cfg.get("f0_method", "rmvpe"))
        fx_filter = line_data.get(
            "filter", line_data.get("fx", char_cfg.get("filter", None))
        )
        sfx = line_data.get("sfx", line_data.get("sound_effect", None))
        sfx_pos = line_data.get("sfx_position", "after")
        pause_after = float(line_data.get("pause_after", self.pause_between))
        audio_file = line_data.get(
            "audio", line_data.get("audio_file", line_data.get("input_audio", None))
        )

        # Determine TTS voice
        tts_voice = line_data.get(
            "tts_voice",
            line_data.get("voice", char_cfg.get("tts_voice", char_cfg.get("voice"))),
        )
        if not tts_voice:
            text = line_data.get("script") or line_data.get("text") or ""
            if is_japanese_text(text):
                tts_voice = "ja-JP-NanamiNeural"
            else:
                tts_voice = "en-US-AnaNeural"

        # Resolve RVC model
        pth_path, index_path = (
            resolve_model(model_query) if model_query else (None, None)
        )

        return {
            "author": author_name,
            "model_path": pth_path,
            "index_path": index_path,
            "pitch": int(pitch),
            "tts_voice": tts_voice,
            "speed": speed,
            "tts_pitch": tts_pitch,
            "tts_volume": tts_vol,
            "volume_gain": volume,
            "influence": influence,
            "volume_envelope": vol_envelope,
            "f0_method": f0_method,
            "filter": fx_filter,
            "sfx": sfx,
            "sfx_position": sfx_pos,
            "pause_after": pause_after,
            "audio_file": audio_file,
        }

    def process(self):
        """Executes the meme generation pipeline."""
        print("=" * 76)
        print("  MEME AUDIO GENERATOR")
        print(f"  Project Name:     {self.project_name}")
        print(f"  Output Directory: {self.project_dir}")
        print(f"  Dialogue Lines:   {len(self.script)}")
        print(f"  MP3 Quality:      {self.quality.upper()}")
        print(f"  Naming Style:     {self.naming_mode}")
        print(f"  Combined Master:  {'Enabled' if self.combine else 'Disabled'}")
        print("=" * 76)

        temp_dir = tempfile.mkdtemp(prefix="meme_")
        dialogue_segments: List[Tuple[AudioSegment, float]] = []
        exported_files: List[dict] = []
        used_slugs: Dict[str, int] = {}

        t_start = time.time()

        try:
            for idx, line in enumerate(self.script, start=1):
                author = (
                    line.get("author")
                    or line.get("char")
                    or line.get("speaker")
                    or line.get("name")
                    or "narrator"
                )
                text = (
                    line.get("script")
                    or line.get("text")
                    or line.get("line")
                    or line.get("content")
                    or ""
                )
                text = text.strip()
                audio_override = (
                    line.get("audio")
                    or line.get("audio_file")
                    or line.get("input_audio")
                )

                if not text and not audio_override:
                    print(
                        f"  [Line {idx:02d}] Skipped: Empty text and no audio provided."
                    )
                    continue

                cfg = self.resolve_char_config(author, line)

                # 1. Filename Generation
                slug_source = (
                    text
                    if text
                    else os.path.splitext(os.path.basename(audio_override))[0]
                )
                slug = extract_snippet_slug(slug_source, min_len=5, max_len=10)
                base_slug = f"{author}_{slug}"

                if self.naming_mode == "numbered":
                    filename = f"{idx:02d}_{base_slug}.mp3"
                else:
                    if base_slug in used_slugs:
                        used_slugs[base_slug] += 1
                        filename = f"{base_slug}_{used_slugs[base_slug]}.mp3"
                    else:
                        used_slugs[base_slug] = 1
                        filename = f"{base_slug}.mp3"

                final_mp3_path = os.path.join(self.project_dir, filename)

                if audio_override:
                    print(
                        f'\n[{idx:02d}/{len(self.script):02d}] {author} [Audio File]: "{audio_override}"'
                    )
                else:
                    print(f'\n[{idx:02d}/{len(self.script):02d}] {author}: "{text}"')

                print(f"      -> Output file: {filename}")
                print(
                    f"      -> Voice: {cfg['tts_voice']} | Model: {Path(cfg['model_path']).stem if cfg['model_path'] else 'TTS Direct'} (pitch={cfg['pitch']:+d})"
                )

                # 2. Source Audio: either Audio File Override or Edge-TTS Synthesis
                if audio_override:
                    clean_audio = os.path.expanduser(audio_override)
                    if not os.path.isfile(clean_audio):
                        cand = os.path.join(AUDIO_DIR, clean_audio)
                        if os.path.isfile(cand):
                            clean_audio = cand
                        else:
                            raise FileNotFoundError(
                                f"Audio file '{audio_override}' not found."
                            )
                    source_audio_file = clean_audio
                else:
                    raw_tts_file = os.path.join(temp_dir, f"line_{idx:02d}_raw.mp3")
                    asyncio.run(
                        synthesize_edge_tts(
                            text=text,
                            voice=cfg["tts_voice"],
                            rate=cfg["speed"],
                            volume=cfg["tts_volume"],
                            pitch=cfg["tts_pitch"],
                            output_path=raw_tts_file,
                        )
                    )
                    source_audio_file = raw_tts_file

                # 3. RVC Voice Conversion (if model provided)
                if cfg["model_path"]:
                    rvc_wav_file = os.path.join(temp_dir, f"line_{idx:02d}_rvc.wav")
                    vc = self.get_voice_converter()
                    vc.convert_audio(
                        audio_input_path=source_audio_file,
                        audio_output_path=rvc_wav_file,
                        model_path=cfg["model_path"],
                        index_path=cfg["index_path"] or "",
                        pitch=cfg["pitch"],
                        f0_method=cfg["f0_method"],
                        index_rate=cfg["influence"],
                        volume_envelope=cfg["volume_envelope"],
                        protect=0.33,
                        export_format="WAV",
                    )
                    active_audio_path = rvc_wav_file
                else:
                    active_audio_path = source_audio_file

                # 4. Audio Filters / FX
                if cfg["filter"]:
                    print(f"      -> Applying filter preset: '{cfg['filter']}'")
                    active_audio_path = apply_ffmpeg_fx(
                        active_audio_path, cfg["filter"]
                    )

                # 5. Volume & SFX adjustments with Pydub
                seg = AudioSegment.from_file(active_audio_path)
                if cfg["volume_gain"] != 0.0:
                    seg = seg + cfg["volume_gain"]

                # Optional SFX attachment
                if cfg["sfx"] and os.path.isfile(cfg["sfx"]):
                    sfx_seg = AudioSegment.from_file(cfg["sfx"])
                    if cfg["sfx_position"] == "before":
                        seg = sfx_seg + seg
                    elif cfg["sfx_position"] == "overlay":
                        seg = seg.overlay(sfx_seg)
                    else:  # after
                        seg = seg + sfx_seg

                # 6. Export line MP3
                export_compressed_mp3(seg, final_mp3_path, quality=self.quality)
                fsize_kb = os.path.getsize(final_mp3_path) / 1024
                print(
                    f"      [+] Exported: {filename} ({fsize_kb:.1f} KB, duration: {len(seg)/1000:.2f}s)"
                )

                exported_files.append(
                    {
                        "index": idx,
                        "author": author,
                        "text": text,
                        "filename": filename,
                        "duration_s": len(seg) / 1000,
                        "size_kb": fsize_kb,
                    }
                )

                dialogue_segments.append((seg, cfg["pause_after"]))

            # 7. Stitch combined conversation track
            full_master_file = None
            if self.combine and dialogue_segments:
                print("\n" + "-" * 76)
                print("  Stitching full conversation track...")
                master_dialogue = AudioSegment.empty()

                for seg, pause_after_s in dialogue_segments:
                    master_dialogue += seg
                    if pause_after_s > 0:
                        master_dialogue += AudioSegment.silent(
                            duration=int(pause_after_s * 1000)
                        )

                # Background Music (BGM) mixing if specified
                if self.bgm_path and os.path.isfile(self.bgm_path):
                    print(
                        f"  Mixing background music: {self.bgm_path} (gain: {self.bgm_volume:+.1f} dB)"
                    )
                    bgm = AudioSegment.from_file(self.bgm_path)
                    bgm = bgm + self.bgm_volume

                    # Standardize format
                    bgm = bgm.set_frame_rate(master_dialogue.frame_rate).set_channels(
                        master_dialogue.channels
                    )

                    # Loop or trim BGM to match dialogue length + 1.5s outro
                    target_len = len(master_dialogue) + 1500
                    if len(bgm) < target_len:
                        repeats = (target_len // len(bgm)) + 1
                        bgm = bgm * repeats
                    bgm = bgm[:target_len].fade_out(1500)

                    # Overlay dialogue on top of BGM
                    master_track = bgm.overlay(master_dialogue)
                else:
                    master_track = master_dialogue

                full_filename = f"{self.project_name}_full.mp3"
                full_master_file = os.path.join(self.project_dir, full_filename)
                export_compressed_mp3(
                    master_track, full_master_file, quality=self.quality
                )
                full_mb = os.path.getsize(full_master_file) / (1024 * 1024)
                print(
                    f"  [+] Master Audio Exported: {full_filename} ({full_mb:.2f} MB, {len(master_track)/1000:.1f}s)"
                )

            # Save a project metadata summary inside the folder
            meta_path = os.path.join(self.project_dir, "project_summary.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "project_name": self.project_name,
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "total_lines": len(exported_files),
                        "quality": self.quality,
                        "files": exported_files,
                    },
                    f,
                    indent=2,
                )

            total_elapsed = time.time() - t_start

            print("\n" + "=" * 76)
            print("  ALL MEME AUDIO GENERATED SUCCESSFULLY!")
            print(f"  Project Folder: {self.project_dir}")
            print(f"  Total Lines:    {len(exported_files)}")
            print(f"  Total Time:     {total_elapsed:.1f}s")
            if full_master_file:
                print(f"  Combined Track: {full_master_file}")
            print("=" * 76)

        finally:
            if self.clean_temp and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(
        description="Meme Audio Script: JSON-driven Multi-Character Voice Synthesis & Dialogue Generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate from JSON script file:
  ./meme project.json
  python meme.py project.json

  # Generate with numbered prefix (01_miku_hello.mp3):
  ./meme project.json --numbered

  # Generate with compact MP3 compression:
  ./meme project.json --quality compact

  # Initialize a starter project.json:
  ./meme --init my_meme.json

  # Inspect available models and recommended voices:
  ./meme --list-models
  ./meme --list-voices
  ./meme --example
        """,
    )

    parser.add_argument(
        "json_file",
        nargs="?",
        default=None,
        help="Path to JSON project file containing project_name, chars, and script.",
    )
    parser.add_argument(
        "-j",
        "--json",
        dest="json_str",
        default=None,
        help="Raw JSON string directly from CLI or piped input.",
    )
    parser.add_argument(
        "-n",
        "--numbered",
        action="store_true",
        help="Prefix output filenames with line order index (e.g. 01_miku_hello.mp3).",
    )
    parser.add_argument(
        "-b",
        "--quality",
        choices=["standard", "compact", "128k", "192k", "320k"],
        default=None,
        help="MP3 compression preset (default: standard ~190k VBR).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Override base directory where project folder is placed.",
    )
    parser.add_argument(
        "--no-combine",
        action="store_true",
        help="Skip generating the combined master conversation track.",
    )
    parser.add_argument(
        "-l",
        "--list-models",
        action="store_true",
        help="List available RVC character voice models.",
    )
    parser.add_argument(
        "-v",
        "--list-voices",
        action="store_true",
        help="List recommended Edge-TTS voices.",
    )
    parser.add_argument(
        "-e",
        "--example",
        action="store_true",
        help="Print an annotated example project JSON.",
    )
    parser.add_argument(
        "--init",
        nargs="?",
        const="meme_project.json",
        default=None,
        help="Create a template project JSON file in current directory (default: meme_project.json).",
    )

    args = parser.parse_args()

    # Utilities
    if args.list_models:
        print_available_models()
        return

    if args.list_voices:
        print_recommended_voices()
        return

    if args.example:
        print(json.dumps(generate_example_project(), indent=2))
        return

    if args.init:
        init_file = args.init
        if os.path.exists(init_file):
            print(f"File '{init_file}' already exists. Overwrite? (y/n): ", end="")
            ans = input().strip().lower()
            if ans != "y":
                print("Aborted.")
                return
        with open(init_file, "w", encoding="utf-8") as f:
            json.dump(generate_example_project(), f, indent=2)
        print(f"[+] Created starter meme project: {init_file}")
        print(f"    Run it with: ./meme {init_file}")
        return

    # Load JSON data
    project_data = None
    if args.json_str:
        try:
            project_data = json.loads(args.json_str)
        except json.JSONDecodeError as e:
            print(f"Error parsing CLI JSON string: {e}")
            sys.exit(1)
    elif args.json_file:
        filepath = os.path.expanduser(args.json_file)
        if not os.path.isfile(filepath):
            print(f"Error: JSON file '{filepath}' not found.")
            sys.exit(1)
        with open(filepath, "r", encoding="utf-8") as f:
            try:
                project_data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Error parsing '{filepath}': {e}")
                sys.exit(1)
    else:
        # Check if piped from stdin
        if not sys.stdin.isatty():
            try:
                project_data = json.load(sys.stdin)
            except Exception:
                pass

    if not project_data:
        parser.print_help()
        print("\n")
        print_available_models()
        print("\nTip: Run './meme --init' to generate a starter project file!")
        sys.exit(1)

    if args.output_dir:
        project_data["output_dir"] = args.output_dir

    if args.no_combine:
        project_data["combine"] = False

    pipeline = MemePipeline(
        project_data=project_data,
        force_numbered=args.numbered,
        custom_quality=args.quality,
    )
    pipeline.process()


if __name__ == "__main__":
    main()

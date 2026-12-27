#!/usr/bin/env python3
"""
meme_studio.py - Interactive Web Studio Backend for Meme & Dialogue Audio Generation

Features:
- FastAPI backend serving interactive audio production Web GUI.
- Per-line input mode toggle: TTS (default), Browser Mic Recording, or Audio File Upload.
- Real-time in-browser microphone capture with MediaRecorder API.
- Instant per-line RVC character voice conversion and preview playback.
- Master dialogue stitching with customizable pauses and background music.
- Live JSON import, editing, and export.

Usage:
    python meme_studio.py [--port 5050] [--host 0.0.0.0]
    ./meme-studio
"""

import os
import sys
import re
import time
import json
import shutil
import argparse
import tempfile
import subprocess
from typing import Optional

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydub import AudioSegment
import edge_tts

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "assets", "audios")
WEB_DIR = os.path.join(PROJECT_ROOT, "web")
RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "recordings")
os.makedirs(RECORDINGS_DIR, exist_ok=True)
AVATARS_DIR = os.path.join(PROJECT_ROOT, "assets", "avatars")
os.makedirs(AVATARS_DIR, exist_ok=True)
TEST_DIR = os.path.join(PROJECT_ROOT, "test")

# Filter presets
FX_PRESETS = {
    "none": "",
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

POPULAR_VOICES = [
    {
        "label": "English (US) Female - Ana (Expressive / Cartoon)",
        "id": "en-US-AnaNeural",
    },
    {
        "label": "English (US) Female - Jenny (Natural / Soft)",
        "id": "en-US-JennyNeural",
    },
    {
        "label": "English (US) Female - Aria (Confident / Sassy)",
        "id": "en-US-AriaNeural",
    },
    {
        "label": "English (US) Male - Christopher (Deep / Narrative)",
        "id": "en-US-ChristopherNeural",
    },
    {"label": "English (US) Male - Guy (Casual / Friendly)", "id": "en-US-GuyNeural"},
    {"label": "English (US) Male - Eric (Youthful)", "id": "en-US-EricNeural"},
    {"label": "English (US) Multilingual - Ava", "id": "en-US-AvaMultilingualNeural"},
    {"label": "Japanese Female - Nanami (Natural Anime)", "id": "ja-JP-NanamiNeural"},
    {"label": "Japanese Female - Aoi (Cute / High-Energy)", "id": "ja-JP-AoiNeural"},
    {"label": "Japanese Male - Keita (Young Energetic)", "id": "ja-JP-KeitaNeural"},
    {"label": "Spanish (Mexico) Female - Dalia", "id": "es-MX-DaliaNeural"},
    {"label": "Spanish (Mexico) Male - Jorge", "id": "es-MX-JorgeNeural"},
]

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


def get_available_models():
    """Returns list of models in logs/."""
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
                    index_file = ""
                    for idx in os.listdir(root):
                        if idx.endswith(".index") and "trained" not in idx:
                            index_file = os.path.join(root, idx)
                            break
                    models.append(
                        {
                            "name": model_name,
                            "folder": folder_name,
                            "pth_path": full_pth,
                            "index_path": index_file,
                            "size_mb": round(
                                os.path.getsize(full_pth) / (1024 * 1024), 1
                            ),
                        }
                    )
    models.sort(key=lambda x: x["name"].lower())
    return models


def resolve_model(query: str):
    """Finds model and index path."""
    if not query or query.lower() in ("none", "null", "false", ""):
        return None, None
    clean_query = os.path.expanduser(query.strip("'\""))
    query_lower = clean_query.lower().strip()
    if query_lower in MODEL_ALIASES:
        query_lower = MODEL_ALIASES[query_lower].lower()

    if os.path.isfile(clean_query) and clean_query.endswith(".pth"):
        pth = os.path.abspath(clean_query)
        base = os.path.dirname(pth)
        idx_p = ""
        for f in os.listdir(base):
            if f.endswith(".index") and "trained" not in f:
                idx_p = os.path.join(base, f)
                break
        return pth, idx_p

    for m in get_available_models():
        if (
            query_lower == m["name"].lower()
            or query_lower == m["folder"].lower()
            or query_lower in m["name"].lower()
        ):
            return m["pth_path"], m["index_path"]
    return None, None


def extract_snippet_slug(text: str, min_len: int = 5, max_len: int = 10) -> str:
    """Extracts 5 to 10 chars/words of clean text for file slug."""
    cleaned = re.sub(r"[^\w\s-]", "", text.strip()).strip()
    words = cleaned.split()
    if not words:
        return "line"
    first = words[0]
    if len(first) >= min_len:
        return first[:max_len].lower()
    res = first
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


def apply_audio_fx(audio_path: str, fx_filter: str) -> str:
    """Applies ffmpeg audio filter."""
    if not fx_filter or fx_filter == "none":
        return audio_path
    filter_chain = FX_PRESETS.get(fx_filter.lower(), fx_filter)
    out_path = audio_path.rsplit(".", 1)[0] + "_fx.wav"
    cmd = ["ffmpeg", "-y", "-i", audio_path, "-af", filter_chain, out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return audio_path
    return out_path


def export_mp3(segment: AudioSegment, output_path: str, quality: str = "standard"):
    """Exports MP3 with LAME VBR / CBR."""
    q = str(quality).lower().strip()
    if q in ("high", "320k", "320"):
        segment.export(output_path, format="mp3", bitrate="320k")
    elif q in ("compact", "small", "v4"):
        segment.export(
            output_path, format="mp3", parameters=["-q:a", "4", "-joint_stereo", "1"]
        )
    elif q in ("128k", "128"):
        segment.export(output_path, format="mp3", bitrate="128k")
    else:
        # standard
        segment.export(
            output_path, format="mp3", parameters=["-q:a", "2", "-joint_stereo", "1"]
        )


# Singleton VoiceConverter
_converter = None


def get_converter():
    global _converter
    if _converter is None:
        from rvc.infer.infer import VoiceConverter

        _converter = VoiceConverter()
    return _converter


# Initialize FastAPI App
app = FastAPI(
    title="Meme Studio", description="Interactive Meme & Dialogue Audio Studio"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = os.path.join(WEB_DIR, "index.html")
    if not os.path.isfile(index_file):
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    with open(index_file, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/models")
async def list_models():
    return {"models": get_available_models()}


@app.get("/api/voices")
async def list_voices():
    return {"popular": POPULAR_VOICES}


@app.get("/api/projects")
async def list_projects():
    """Scans for available project json files."""
    found = []
    # Current directory
    for f in os.listdir(PROJECT_ROOT):
        if f.endswith(".json") and f not in ("package.json", "tsconfig.json"):
            found.append(
                {
                    "name": f,
                    "path": os.path.relpath(
                        os.path.join(PROJECT_ROOT, f), PROJECT_ROOT
                    ),
                }
            )
    # jsons directory
    jsons_dir = os.path.join(PROJECT_ROOT, "jsons")
    if os.path.isdir(jsons_dir):
        for root, dirs, files in os.walk(jsons_dir):
            for f in files:
                if f.endswith(".json"):
                    full_p = os.path.join(root, f)
                    rel_p = os.path.relpath(full_p, PROJECT_ROOT)
                    found.append({"name": rel_p, "path": rel_p})
    return {"projects": found}


@app.get("/api/project/load")
async def load_project(path: str = Query(...)):
    full_path = os.path.abspath(os.path.join(PROJECT_ROOT, path))
    if not os.path.isfile(full_path):
        raise HTTPException(status_code=404, detail=f"File '{path}' not found.")
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {"success": True, "path": path, "data": data}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/project/save")
async def save_project(payload: dict):
    path = payload.get("path") or "meme_project.json"
    data = payload.get("data")
    if not data:
        raise HTTPException(status_code=400, detail="Missing project data.")
    full_path = os.path.abspath(os.path.join(PROJECT_ROOT, path))
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"success": True, "path": path}


@app.get("/api/scripts/tree")
async def get_scripts_tree(q: Optional[str] = Query(None)):
    """
    Returns folder-structured script list with metadata (character count, line count, modified time).
    """
    jsons_dir = os.path.join(PROJECT_ROOT, "jsons")
    result = {"folders": {}, "root_files": []}

    def process_file(full_path, folder_name=""):
        try:
            rel_p = os.path.relpath(full_path, PROJECT_ROOT)
            with open(full_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            chars = [
                c.get("name")
                for c in data.get("chars", [])
                if isinstance(c, dict) and c.get("name")
            ]
            lines_count = len(data.get("script", []))
            project_name = data.get("project_name") or os.path.basename(full_path)
            stat = os.stat(full_path)

            if q:
                query = q.lower()
                matches = (
                    query in os.path.basename(full_path).lower()
                    or query in folder_name.lower()
                    or query in project_name.lower()
                    or any(query in str(c).lower() for c in chars)
                )
                if not matches:
                    return None

            return {
                "name": os.path.basename(full_path),
                "path": rel_p,
                "project_name": project_name,
                "lines_count": lines_count,
                "chars": chars,
                "modified": int(stat.st_mtime),
                "size_kb": round(stat.st_size / 1024.0, 1),
            }
        except Exception:
            return None

    # Check root jsons
    for f in os.listdir(PROJECT_ROOT):
        if f.endswith(".json") and f not in ("package.json", "tsconfig.json"):
            item = process_file(os.path.join(PROJECT_ROOT, f), "")
            if item:
                result["root_files"].append(item)

    # Check jsons/ folder hierarchy
    if os.path.isdir(jsons_dir):
        for root, dirs, files in os.walk(jsons_dir):
            rel_folder = os.path.relpath(root, jsons_dir)
            if rel_folder == ".":
                folder_key = "jsons"
            else:
                folder_key = f"jsons/{rel_folder}"

            folder_items = []
            for f in sorted(files):
                if f.endswith(".json"):
                    item = process_file(os.path.join(root, f), folder_key)
                    if item:
                        folder_items.append(item)
            if folder_items or (not q and rel_folder != "."):
                result["folders"][folder_key] = {
                    "folder": folder_key,
                    "rel_folder": rel_folder if rel_folder != "." else "root",
                    "files": folder_items,
                }

    return result


@app.get("/api/avatar")
async def get_avatar(file: str = Query("default.png")):
    filename = os.path.basename(file)
    target = os.path.join(AVATARS_DIR, filename)
    if not os.path.isfile(target):
        target = os.path.join(AVATARS_DIR, "default.png")
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="Avatar not found")
    return FileResponse(target, media_type="image/png")


@app.post("/api/upload/avatar")
async def upload_avatar(
    avatar: UploadFile = File(...), char_name: str = Form("character")
):
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", char_name.lower())
    timestamp = int(time.time())
    ext = os.path.splitext(avatar.filename)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    filename = f"{safe_name}_{timestamp}{ext}"
    dest = os.path.join(AVATARS_DIR, filename)

    with open(dest, "wb") as f:
        shutil.copyfileobj(avatar.file, f)

    if ext != ".png":
        try:
            from PIL import Image

            png_dest = os.path.join(AVATARS_DIR, f"{safe_name}_{timestamp}.png")
            im = Image.open(dest).convert("RGBA")
            im.save(png_dest, "PNG")
            try:
                os.remove(dest)
            except Exception:
                pass
            filename = f"{safe_name}_{timestamp}.png"
        except Exception:
            pass

    return {
        "success": True,
        "filename": filename,
        "avatar_url": f"/api/avatar?file={filename}",
    }


@app.get("/api/library")
async def get_audio_library():
    """
    Scans test/ and other output directories for completed dialogue audio and clips.
    """
    library = []

    if os.path.isdir(TEST_DIR):
        for entry in sorted(os.listdir(TEST_DIR)):
            entry_path = os.path.join(TEST_DIR, entry)
            if os.path.isdir(entry_path):
                proj_name = entry
                summary_file = os.path.join(entry_path, "project_summary.json")
                summary_data = {}
                if os.path.isfile(summary_file):
                    try:
                        with open(summary_file, "r", encoding="utf-8") as sf:
                            summary_data = json.load(sf)
                    except Exception:
                        pass

                full_mp3_path = None
                clips = []
                for f in sorted(os.listdir(entry_path)):
                    if f.endswith(".mp3") or f.endswith(".wav"):
                        f_path = os.path.join(entry_path, f)
                        rel_f = os.path.relpath(f_path, PROJECT_ROOT)
                        if f.endswith("_full.mp3"):
                            full_mp3_path = f_path
                        else:
                            clips.append(
                                {
                                    "filename": f,
                                    "path": rel_f,
                                    "url": f"/api/audio/file?path={rel_f}",
                                    "size_kb": round(
                                        os.path.getsize(f_path) / 1024.0, 1
                                    ),
                                }
                            )

                if not full_mp3_path and os.path.isfile(
                    os.path.join(entry_path, f"{proj_name}.mp3")
                ):
                    full_mp3_path = os.path.join(entry_path, f"{proj_name}.mp3")

                stat = os.stat(entry_path)
                full_stat = os.stat(full_mp3_path) if full_mp3_path else None

                library.append(
                    {
                        "project_name": summary_data.get("project_name") or proj_name,
                        "folder": os.path.relpath(entry_path, PROJECT_ROOT),
                        "modified": int(
                            full_stat.st_mtime if full_stat else stat.st_mtime
                        ),
                        "created_at": summary_data.get("created_at") or "",
                        "quality": summary_data.get("quality") or "standard",
                        "total_lines": summary_data.get("total_lines") or len(clips),
                        "full_mp3": (
                            {
                                "filename": os.path.basename(full_mp3_path),
                                "path": os.path.relpath(full_mp3_path, PROJECT_ROOT),
                                "url": f"/api/audio/file?path={os.path.relpath(full_mp3_path, PROJECT_ROOT)}",
                                "size_mb": round(
                                    os.path.getsize(full_mp3_path) / (1024.0 * 1024.0),
                                    2,
                                ),
                            }
                            if full_mp3_path
                            else None
                        ),
                        "summary_files": summary_data.get("files", []),
                        "clips": clips,
                    }
                )

        root_test_full = os.path.join(TEST_DIR, "test_full.mp3")
        if os.path.isfile(root_test_full):
            rel_f = os.path.relpath(root_test_full, PROJECT_ROOT)
            library.insert(
                0,
                {
                    "project_name": "test_root",
                    "folder": "test",
                    "modified": int(os.path.getmtime(root_test_full)),
                    "created_at": "",
                    "quality": "standard",
                    "total_lines": 0,
                    "full_mp3": {
                        "filename": "test_full.mp3",
                        "path": rel_f,
                        "url": f"/api/audio/file?path={rel_f}",
                        "size_mb": round(
                            os.path.getsize(root_test_full) / (1024.0 * 1024.0), 2
                        ),
                    },
                    "summary_files": [],
                    "clips": [],
                },
            )

    return {"projects": library}


@app.post("/api/upload/audio")
async def upload_audio_recording(
    audio: UploadFile = File(...),
    project_name: str = Form("default"),
    line_index: int = Form(1),
):
    """
    Accepts recorded audio from browser MediaRecorder (webm/ogg/wav) or file upload,
    converts it to clean 16kHz WAV, and saves it in recordings/ folder.
    """
    proj_rec_dir = os.path.join(RECORDINGS_DIR, project_name)
    os.makedirs(proj_rec_dir, exist_ok=True)

    timestamp = int(time.time())
    raw_path = os.path.join(
        proj_rec_dir, f"raw_line_{line_index}_{timestamp}_{audio.filename}"
    )
    with open(raw_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    # Convert to standard 16kHz mono WAV for optimal RVC conversion
    clean_wav = os.path.join(proj_rec_dir, f"line_{line_index}_{timestamp}.wav")
    cmd = ["ffmpeg", "-y", "-i", raw_path, "-ar", "16000", "-ac", "1", clean_wav]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback to direct path if ffmpeg fails
        clean_wav = raw_path

    # Get duration
    try:
        seg = AudioSegment.from_file(clean_wav)
        dur_s = round(len(seg) / 1000.0, 2)
    except Exception:
        dur_s = 0.0

    return {
        "success": True,
        "file_path": clean_wav,
        "relative_path": os.path.relpath(clean_wav, PROJECT_ROOT),
        "duration_s": dur_s,
        "audio_url": f"/api/audio/file?path={os.path.relpath(clean_wav, PROJECT_ROOT)}",
    }


@app.post("/api/generate/line")
async def generate_single_line(payload: dict):
    """
    Generates a single dialogue line:
    - Mode: 'tts' (default), 'record', or 'file'
    - Applies RVC voice conversion if model is specified
    - Applies volume gains and audio filter
    - Exports MP3 to project directory
    """
    project_name = payload.get("project_name", "test")
    output_dir = payload.get("output_dir", ".")
    line_index = int(payload.get("line_index", 1))
    author = payload.get("author", "narrator")
    text = payload.get("script", "").strip()
    mode = payload.get("mode", "tts").lower()
    audio_path_input = payload.get("audio_file") or payload.get("recorded_path")

    model_query = payload.get("model")
    pitch = int(payload.get("pitch", 0))
    speed = payload.get("speed", "+0%")
    tts_voice = payload.get("tts_voice", "en-US-AnaNeural")
    volume = float(payload.get("volume", 0.0))
    influence = float(payload.get("influence", 0.75))
    fx_filter = payload.get("filter")
    quality = payload.get("quality", "standard")

    # Project directory
    dest_dir = os.path.abspath(os.path.join(PROJECT_ROOT, output_dir, project_name))
    os.makedirs(dest_dir, exist_ok=True)

    slug_source = text if text else f"line_{line_index}"
    slug = extract_snippet_slug(slug_source)
    filename = f"{author}_{slug}.mp3"
    final_output_path = os.path.join(dest_dir, filename)

    temp_dir = tempfile.mkdtemp(prefix="line_gen_")
    try:
        # Step 1: Obtain source audio
        if mode in ("record", "file") and audio_path_input:
            clean_audio = os.path.abspath(os.path.join(PROJECT_ROOT, audio_path_input))
            if not os.path.isfile(clean_audio):
                raise HTTPException(
                    status_code=404,
                    detail=f"Recorded/input audio '{audio_path_input}' not found.",
                )
            source_audio = clean_audio
        else:
            # Mode TTS
            if not text:
                raise HTTPException(
                    status_code=400, detail="Line text is empty for TTS mode."
                )
            source_audio = os.path.join(temp_dir, f"line_{line_index}_tts.mp3")

            # Format rate
            rate_str = speed if str(speed).endswith("%") else f"{speed:+d}%"
            if not rate_str.startswith(("+", "-")):
                rate_str = f"+{rate_str}"

            comm = edge_tts.Communicate(text, tts_voice, rate=rate_str)
            await comm.save(source_audio)

        # Step 2: RVC Conversion
        pth_path, index_path = resolve_model(model_query)
        if pth_path and os.path.isfile(pth_path):
            rvc_out = os.path.join(temp_dir, f"line_{line_index}_rvc.wav")
            vc = get_converter()
            vc.convert_audio(
                audio_input_path=source_audio,
                audio_output_path=rvc_out,
                model_path=pth_path,
                index_path=index_path or "",
                pitch=pitch,
                f0_method="rmvpe",
                index_rate=influence,
                volume_envelope=1.0,
                protect=0.33,
                export_format="WAV",
            )
            processed_audio = rvc_out
        else:
            processed_audio = source_audio

        # Step 3: Apply filter / FX
        if fx_filter and fx_filter != "none":
            processed_audio = apply_audio_fx(processed_audio, fx_filter)

        # Step 4: Apply volume gain & export MP3
        seg = AudioSegment.from_file(processed_audio)
        if volume != 0.0:
            seg = seg + volume

        export_mp3(seg, final_output_path, quality=quality)

        dur_s = round(len(seg) / 1000.0, 2)
        size_kb = round(os.path.getsize(final_output_path) / 1024.0, 1)

        rel_final = os.path.relpath(final_output_path, PROJECT_ROOT)
        return {
            "success": True,
            "filename": filename,
            "file_path": final_output_path,
            "relative_path": rel_final,
            "audio_url": f"/api/audio/file?path={rel_final}&t={int(time.time())}",
            "duration_s": dur_s,
            "size_kb": size_kb,
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/generate/full")
async def generate_full_project(payload: dict):
    """
    Generates all lines in the project and stitches the full conversation master MP3.
    """
    data = payload.get("data")
    if not data:
        raise HTTPException(status_code=400, detail="Missing project data.")

    project_name = data.get("project_name", "test")
    output_dir = data.get("output_dir", ".")
    pause_between = float(data.get("pause_between", 0.5))
    quality = data.get("quality", "standard")
    bgm_path = data.get("bgm")
    bgm_volume = float(data.get("bgm_volume", -18.0))

    dest_dir = os.path.abspath(os.path.join(PROJECT_ROOT, output_dir, project_name))
    os.makedirs(dest_dir, exist_ok=True)

    chars_map = {
        c["name"].lower().strip(): c for c in data.get("chars", []) if c.get("name")
    }
    script_lines = data.get("script", [])

    generated_lines = []
    dialogue_segments = []

    for idx, line in enumerate(script_lines, start=1):
        author = line.get("author") or "narrator"
        char_cfg = chars_map.get(author.lower().strip(), {})

        line_payload = {
            "project_name": project_name,
            "output_dir": output_dir,
            "line_index": idx,
            "author": author,
            "script": line.get("script", ""),
            "mode": line.get("mode", "tts"),
            "audio_file": line.get("audio")
            or line.get("audio_file")
            or line.get("recorded_path"),
            "model": line.get("model", char_cfg.get("model", author)),
            "pitch": line.get("pitch", char_cfg.get("pitch", 0)),
            "speed": line.get("speed", char_cfg.get("speed", "+0%")),
            "tts_voice": line.get(
                "tts_voice", char_cfg.get("tts_voice", "en-US-AnaNeural")
            ),
            "volume": line.get("volume", char_cfg.get("volume", 0.0)),
            "influence": line.get("influence", char_cfg.get("influence", 0.75)),
            "filter": line.get("filter", char_cfg.get("filter", "none")),
            "quality": quality,
        }

        res = await generate_single_line(line_payload)
        generated_lines.append(res)

        seg = AudioSegment.from_file(res["file_path"])
        pause_s = float(line.get("pause_after", pause_between))
        dialogue_segments.append((seg, pause_s))

    # Stitch full track
    master_dialogue = AudioSegment.empty()
    for seg, p_after in dialogue_segments:
        master_dialogue += seg
        if p_after > 0:
            master_dialogue += AudioSegment.silent(duration=int(p_after * 1000))

    # BGM mixing
    if bgm_path and os.path.isfile(
        os.path.abspath(os.path.join(PROJECT_ROOT, bgm_path))
    ):
        full_bgm_path = os.path.abspath(os.path.join(PROJECT_ROOT, bgm_path))
        bgm = AudioSegment.from_file(full_bgm_path) + bgm_volume
        bgm = bgm.set_frame_rate(master_dialogue.frame_rate).set_channels(
            master_dialogue.channels
        )
        target_len = len(master_dialogue) + 1500
        if len(bgm) < target_len:
            bgm = bgm * ((target_len // len(bgm)) + 1)
        bgm = bgm[:target_len].fade_out(1500)
        master_track = bgm.overlay(master_dialogue)
    else:
        master_track = master_dialogue

    full_filename = f"{project_name}_full.mp3"
    full_output_path = os.path.join(dest_dir, full_filename)
    export_mp3(master_track, full_output_path, quality=quality)

    rel_master = os.path.relpath(full_output_path, PROJECT_ROOT)
    return {
        "success": True,
        "master_filename": full_filename,
        "master_url": f"/api/audio/file?path={rel_master}&t={int(time.time())}",
        "duration_s": round(len(master_track) / 1000.0, 2),
        "size_mb": round(os.path.getsize(full_output_path) / (1024.0 * 1024.0), 2),
        "lines": generated_lines,
        "folder_path": dest_dir,
    }


@app.get("/api/audio/file")
async def get_audio_file(path: str = Query(...)):
    full_path = os.path.abspath(os.path.join(PROJECT_ROOT, path))
    if not os.path.isfile(full_path):
        raise HTTPException(status_code=404, detail="Audio file not found.")
    ext = os.path.splitext(full_path)[1].lower()
    media_type = "audio/mpeg" if ext == ".mp3" else "audio/wav"
    return FileResponse(full_path, media_type=media_type)


def get_lan_ip():
    """Detects local network IP address."""
    try:
        res = subprocess.run(
            ["ip", "-4", "route", "get", "1.1.1.1"], capture_output=True, text=True
        )
        for line in res.stdout.splitlines():
            parts = line.split()
            if "src" in parts:
                return parts[parts.index("src") + 1]
    except Exception:
        pass
    return "127.0.0.1"


def ensure_ssl_certs():
    """Generates self-signed SSL certificate for local HTTPS."""
    certs_dir = os.path.join(PROJECT_ROOT, "certs")
    os.makedirs(certs_dir, exist_ok=True)
    cert_path = os.path.join(certs_dir, "cert.pem")
    key_path = os.path.join(certs_dir, "key.pem")
    if not (os.path.isfile(cert_path) and os.path.isfile(key_path)):
        print("[SSL] Generating self-signed SSL certificate for mobile HTTPS access...")
        cmd = [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            key_path,
            "-out",
            cert_path,
            "-days",
            "365",
            "-nodes",
            "-subj",
            "/CN=MemeStudioLocal",
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    return cert_path, key_path


def main():
    parser = argparse.ArgumentParser(description="Meme Studio Web GUI")
    parser.add_argument(
        "--port",
        type=int,
        default=5050,
        help="Port to run web server on (default: 5050)",
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="Host address (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--ssl",
        action="store_true",
        help="Enable HTTPS with self-signed SSL for mobile microphone WebRTC",
    )
    parser.add_argument("--ssl-cert", default=None, help="Path to SSL certificate file")
    parser.add_argument("--ssl-key", default=None, help="Path to SSL private key file")
    args = parser.parse_args()

    use_ssl = args.ssl or bool(args.ssl_cert)
    protocol = "https" if use_ssl else "http"
    lan_ip = get_lan_ip()

    print("=" * 72)
    print("  MEME AUDIO STUDIO - WEB GUI & BACKEND")
    print(f"  Local URL:   {protocol}://localhost:{args.port}")
    print(f"  Phone/LAN:   {protocol}://{lan_ip}:{args.port}")
    if use_ssl:
        print("  [SSL Active] Mobile in-browser microphone (WebRTC) is enabled!")
        print(
            "  (Accept the self-signed certificate warning once in your phone browser)"
        )
    else:
        print(
            "  [HTTP Active] Live browser mic requires HTTPS on mobile. Use --ssl or the"
        )
        print("  built-in 'Phone Voice App' fallback button.")
    print("=" * 72)

    if use_ssl:
        cert_path = args.ssl_cert
        key_path = args.ssl_key
        if not cert_path or not key_path:
            cert_path, key_path = ensure_ssl_certs()
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            ssl_certfile=cert_path,
            ssl_keyfile=key_path,
            log_level="info",
        )
    else:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

# audio_ai

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=flat-square)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Studio-009688?logo=fastapi&logoColor=white&style=flat-square)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

A local AI voice conversion (RVC) and audio production toolkit built on top of **[Applio](https://github.com/IAHispano/Applio)**, adding an interactive web studio for dialogue/meme production, a JSON-driven batch dialogue generator, and an automated AI cover song pipeline.

---

## Custom Tools Included

### 1. Meme Audio Studio (`meme_studio.py` / `./meme-studio`)
An interactive **FastAPI** web GUI for producing multi-character meme and dialogue audio:
- **Per-line input modes:** Synthesize with Edge-TTS, record directly from a desktop or mobile microphone (with SSL support and native mobile fallback), or upload existing audio clips.
- **Instant RVC conversion:** Convert individual dialogue lines using local RVC character models with real-time preview playback.
- **Master track assembly:** Stitch all lines into a final audio track with configurable pauses and optional background music.
- **Studio UX:** Responsive Claymorphism interface with 3 themes, PNG character avatars, folder explorer, test audio library, and live JSON import/export.

```bash
./meme-studio
# or
python3 meme_studio.py --host 0.0.0.0 --port 5050
```

### 2. JSON Dialogue & Meme Generator (`meme.py` / `./meme`)
Scriptable CLI pipeline that turns a JSON dialogue file (see `example_meme.json`) into voiced character clips and a stitched master MP3:
- Synthesizes lines via **Edge-TTS** and converts voices via **RVC**.
- Applies per-line gain, audio filters (telephone, radio, reverb), and sound effects.
- Exports per-line MP3s plus a combined `<project_name>_full.mp3`.

```bash
./meme --init my_project.json
./meme --list-models
./meme --list-voices
./meme my_project.json
```

### 3. Automated AI Cover Song Generator (`make_cover.py` / `./make-cover.sh`)
End-to-end CLI pipeline for generating AI voice covers:
- Separates vocals and instrumentals using **UVR5 MDX-Net**.
- Applies **RVC** voice conversion with configurable pitch shift, index rate, and volume envelope.
- Mixes and balances vocals with instrumental volume and EQ controls, with automatic LAME VBR MP3 compression (`--quality default|compact|high`) and intermediate WAV stem cleanup (`--clean-stems`).

```bash
python3 make_cover.py --list-models
python3 make_cover.py -s "song.mp3" -m <model_name> -p 0
```

### 4. Applio Web UI (`app.py`)
Includes the full **Applio** Gradio Web UI for RVC inference, model training, voice blending, and TensorBoard monitoring.

```bash
# Linux / macOS
./run-install.sh
./run-applio.sh

# Windows
run-install.bat
run-applio.bat
```

---

## Docker Support

Both CPU (`Dockerfile`) and CUDA GPU (`Dockerfile_cuda`) containers are provided along with `docker-compose.yaml`:

```bash
docker compose up --build
```

---

## Project Layout

```text
audio_ai/
├── meme_studio.py / meme-studio   # Interactive FastAPI Meme Audio Studio
├── meme.py / meme                 # JSON-driven Edge-TTS + RVC dialogue CLI
├── make_cover.py / make-cover.sh  # Automated UVR5 + RVC AI cover song CLI
├── split-audio.sh                 # Audio splitting helper
├── app.py / core.py               # Applio Gradio Web UI & core engine
├── rvc/                           # RVC inference & training modules
├── tabs/                          # Gradio UI tabs
├── web/                           # Frontend assets for Meme Audio Studio
└── assets/                        # Avatars, i18n, configs, notebooks
```

---

## Credits & License

- Built on top of **[Applio](https://github.com/IAHispano/Applio)** by **AI Hispano** (and upstream references `rvc-cli` and `gradio-screen-recorder`).
- Licensed under the [MIT License](LICENSE). See [TERMS_OF_USE.md](TERMS_OF_USE.md) for responsible usage guidelines.

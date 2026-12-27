import os
import sys
import time
import torch
import gradio as gr

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

from assets.i18n.i18n import I18nAuto
from assets.app_shell import step_card

i18n = I18nAuto()

UVR_MODELS_DIR = os.path.join(now_dir, "assets", "uvr_models")
AUDIO_DIR = os.path.join(now_dir, "assets", "audios")
os.makedirs(UVR_MODELS_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

DEFAULT_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"

AUDIO_EXTS = (
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".mp4",
    ".aac",
    ".alac",
    ".wma",
    ".aiff",
    ".webm",
)


def get_available_uvr_models():
    """List model files available in assets/uvr_models/"""
    models = []
    if os.path.isdir(UVR_MODELS_DIR):
        for f in os.listdir(UVR_MODELS_DIR):
            if f.endswith((".onnx", ".ckpt", ".pth")) and not f.startswith("."):
                models.append(f)
    if DEFAULT_MODEL not in models:
        models.insert(0, DEFAULT_MODEL)
    else:
        # Move default model to first position
        models.remove(DEFAULT_MODEL)
        models.insert(0, DEFAULT_MODEL)
    return models


def get_available_audio_files():
    """List audio files in assets/audios/"""
    files = []
    if os.path.isdir(AUDIO_DIR):
        for f in sorted(os.listdir(AUDIO_DIR)):
            if f.endswith(AUDIO_EXTS) and not f.startswith("."):
                files.append(f)
    return files


def run_separation(
    audio_upload,
    audio_select,
    model_name,
    output_format,
    progress=gr.Progress(),
):
    """Run UVR5 separation using audio-separator with GPU acceleration."""
    input_path = None

    if audio_upload is not None:
        input_path = audio_upload
    elif audio_select and audio_select != "":
        input_path = os.path.join(AUDIO_DIR, audio_select)

    if not input_path or not os.path.isfile(input_path):
        return (
            "Error: Please upload an audio file or select one from the library.",
            None,
            None,
            "",
        )

    progress(0.1, desc="Initializing Audio Separator (GPU)...")
    start_time = time.time()

    try:
        from audio_separator.separator import Separator

        separator = Separator(
            model_file_dir=UVR_MODELS_DIR,
            output_dir=AUDIO_DIR,
            output_format=output_format.upper(),
        )

        progress(0.2, desc=f"Loading UVR model: {model_name}...")
        separator.load_model(model_name)

        progress(0.4, desc="Separating vocals and instrumentals...")
        output_files = separator.separate(input_path)

        elapsed = time.time() - start_time

        # Identify stems
        vocals_path = None
        instrumental_path = None

        for fname in output_files:
            full_path = (
                os.path.join(AUDIO_DIR, fname) if not os.path.isabs(fname) else fname
            )
            lower = fname.lower()
            if "vocal" in lower:
                vocals_path = full_path
            elif "inst" in lower or "instrumental" in lower or "karaoke" in lower:
                instrumental_path = full_path

        # If one stem could not be matched by name, assign by order
        if not vocals_path and len(output_files) >= 1:
            vocals_path = os.path.join(AUDIO_DIR, output_files[0])
        if not instrumental_path and len(output_files) >= 2:
            instrumental_path = os.path.join(AUDIO_DIR, output_files[1])

        # Clear GPU cache after processing
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        msg = (
            f"Separation completed successfully in {elapsed:.1f}s!\n\n"
            f"Vocals: {os.path.basename(vocals_path) if vocals_path else 'N/A'}\n"
            f"Instrumental: {os.path.basename(instrumental_path) if instrumental_path else 'N/A'}\n\n"
            f"Both files are saved in: assets/audios/\n"
            f"You can now select the vocals track directly in the Inference tab for AI Voice Conversion!"
        )

        return msg, vocals_path, instrumental_path, msg

    except Exception as e:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        error_msg = f"Error during separation: {str(e)}"
        print(error_msg)
        return error_msg, None, None, error_msg


def separator_tab():
    with step_card(
        1,
        "Audio Source & Model",
        i18n,
        description="Select or upload the audio song you want to split into Vocals and Instrumental.",
    ):
        with gr.Row():
            audio_upload = gr.Audio(
                label=i18n("Upload Audio File"),
                type="filepath",
            )
            with gr.Column():
                audio_files = get_available_audio_files()
                audio_select = gr.Dropdown(
                    label=i18n("Or Select Existing Audio from Library"),
                    choices=audio_files,
                    value=audio_files[0] if audio_files else None,
                    interactive=True,
                )
                refresh_audio_btn = gr.Button(
                    i18n("Refresh Audio Library"), variant="secondary", size="sm"
                )

        with gr.Row():
            uvr_models = get_available_uvr_models()
            model_dropdown = gr.Dropdown(
                label=i18n("Separation Model (UVR5 / MDX-Net)"),
                info=i18n(
                    "UVR-MDX-NET-Inst_HQ_3 produces clean vocals & high-fidelity instrumentals."
                ),
                choices=uvr_models,
                value=uvr_models[0] if uvr_models else DEFAULT_MODEL,
                interactive=True,
            )
            refresh_models_btn = gr.Button(
                i18n("Refresh Models"), variant="secondary", size="sm"
            )
            output_format = gr.Dropdown(
                label=i18n("Output Format"),
                choices=["WAV", "FLAC", "MP3"],
                value="WAV",
                interactive=True,
            )

    with step_card(
        2,
        "Separation & Results",
        i18n,
        description="Click Separate to run GPU-accelerated vocal separation. The output tracks will be ready for voice conversion.",
    ):
        separate_btn = gr.Button(
            value=i18n("Separate Vocals & Instrumental"),
            variant="primary",
            size="lg",
        )

        status_output = gr.Textbox(
            label=i18n("Separation Status"),
            interactive=False,
            lines=4,
            placeholder=i18n(
                "Status and saved file paths will appear here after separation..."
            ),
        )

        with gr.Row():
            vocals_output = gr.Audio(
                label=i18n("Separated Vocals (Acapella)"),
                type="filepath",
                interactive=False,
            )
            instrumental_output = gr.Audio(
                label=i18n("Separated Instrumental (Karaoke)"),
                type="filepath",
                interactive=False,
            )

    # Event handlers
    def _refresh_audio():
        updated = get_available_audio_files()
        val = updated[0] if updated else None
        return gr.update(choices=updated, value=val)

    def _refresh_models():
        updated = get_available_uvr_models()
        val = updated[0] if updated else DEFAULT_MODEL
        return gr.update(choices=updated, value=val)

    refresh_audio_btn.click(fn=_refresh_audio, outputs=[audio_select])
    refresh_models_btn.click(fn=_refresh_models, outputs=[model_dropdown])

    separate_btn.click(
        fn=run_separation,
        inputs=[audio_upload, audio_select, model_dropdown, output_format],
        outputs=[status_output, vocals_output, instrumental_output, status_output],
    )

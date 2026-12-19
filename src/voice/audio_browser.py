"""Browse and play audio from the `libri-light` Modal Volume.

One-time extract (tar -> .flac files in the volume):
    modal run src/voice/audio_browser.py::extract

Dev server (temporary URL, hot reload):
    modal serve src/voice/audio_browser.py

Persistent deploy:
    modal deploy src/voice/audio_browser.py
"""
import modal
from pathlib import Path

MINUTES = 60

app = modal.App("audio-browser")
libri_volume = modal.Volume.from_name("libri-light", create_if_missing=True)
DATA_ROOT = Path("/data")
TAR_NAME = "small-libri-light.tar"
EXTRACT_DIR = DATA_ROOT  # extracted/small/<speaker>/<book>/*.flac

ui_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("gradio~=5.0", "fastapi[standard]", "soundfile", "numpy", "matplotlib")
)


@app.function(image=modal.Image.debian_slim(python_version="3.11"),
              volumes={DATA_ROOT: libri_volume}, timeout=120 * MINUTES)
def extract():
    """Extract the tar into the volume once. Skips if already done."""
    import subprocess

    libri_volume.reload()
    marker = EXTRACT_DIR / ".done"
    if marker.exists():
        print("Already extracted.")
        return
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    # Also acts as an integrity check: tar exits non-zero on a truncated archive.
    subprocess.run(["tar", "-xf", str(DATA_ROOT / TAR_NAME), "-C", str(EXTRACT_DIR)], check=True)
    marker.touch()
    libri_volume.commit()
    print("Extraction done.")


@app.function(image=ui_image, volumes={DATA_ROOT: libri_volume}, max_containers=1,
              scaledown_window=10 * MINUTES)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def ui():
    import tempfile
    import gradio as gr
    import numpy as np
    import soundfile as sf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fastapi import FastAPI

    libri_volume.reload()
    root = EXTRACT_DIR / "small"

    def subdirs(p: Path):
        return sorted(d.name for d in p.iterdir() if d.is_dir()) if p.exists() else []

    def books(speaker):
        return gr.update(choices=subdirs(root / speaker) if speaker else [], value=None)

    def files(speaker, book):
        if not (speaker and book):
            return gr.update(choices=[], value=None)
        names = sorted(f.name for f in (root / speaker / book).glob("*.flac"))
        return gr.update(choices=names, value=None)

    def load(speaker, book, name):
        if not (speaker and book and name):
            return None, None, ""
        path = root / speaker / book / name
        data, sr = sf.read(path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        info = f"{path.relative_to(root)}\n{len(data) / sr:.1f} s · {sr} Hz · {path.stat().st_size / 1e6:.1f} MB"

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), constrained_layout=True)
        # Downsample for plotting (long recordings are millions of samples).
        step = max(1, len(data) // 20000)
        t = np.arange(0, len(data), step) / sr
        ax1.plot(t, data[::step], linewidth=0.5)
        ax1.set_xlim(0, len(data) / sr)
        ax1.set_ylabel("amplitude")
        ax2.specgram(data, Fs=sr, NFFT=1024, noverlap=512)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("Hz")
        plt.close(fig)

        # Browsers decode FLAC inconsistently (notably Safari / Web Audio), so hand the
        # player a 16-bit WAV instead. 16 kHz mono ≈ 32 KB/s, fine for these files.
        wav_path = Path(tempfile.gettempdir()) / "audio-browser" / speaker / book / (path.stem + ".wav")
        if not wav_path.exists():
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav_path, data, sr, subtype="PCM_16")
        return str(wav_path), fig, info
       
    with gr.Blocks(title="Libri-Light browser") as demo:
        gr.Markdown("## Libri-Light browser")
        if not subdirs(root):
            gr.Markdown("**No extracted data found.** Run `modal run src/voice/audio_browser.py::extract` first.")
        with gr.Row():
            speaker = gr.Dropdown(subdirs(root), label="Speaker")
            book = gr.Dropdown([], label="Book")
            file = gr.Dropdown([], label="File")
        info = gr.Textbox(label="Info", lines=2)
        audio = gr.Audio(label="Player", type="filepath")
        plot = gr.Plot(label="Waveform / spectrogram")

        speaker.change(books, speaker, book)
        book.change(files, [speaker, book], file)
        file.change(load, [speaker, book, file], [audio, plot, info])

    return gr.mount_gradio_app(FastAPI(), demo.queue(), path="/", allowed_paths=[str(DATA_ROOT)])

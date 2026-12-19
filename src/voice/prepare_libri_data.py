# This is our entrypoint.
import modal
from pathlib import Path
import logging


MINUTES = 60

logger = logging.getLogger(__name__)

# Init Modal app
app = modal.App("simple-tts")

# Modal Volume that contains libri-light dataset
libri_volume = modal.Volume.from_name("libri-light", create_if_missing=True) # this assumes that the volume was already created before.
DATA_ROOT = Path("/data")

download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(["requests", "tqdm"])
)
@app.function(image=download_image, volumes={DATA_ROOT: libri_volume}, timeout=60 * MINUTES)
def download_libri_light():
    """ Download the data and save it into our Modal Volume.
    """
    logger.info("""
        Prepare to download the small libri light dataset.
        Because the dataset is very large (~35 GB) so we will
        perform data streaming on the smaller data chunks.
    """)
    import requests
    from tqdm import tqdm

    SMALL_LIBRI_URL = "https://dl.fbaipublicfiles.com/librilight/data/small.tar"
    small_libri_filename = "small-libri-light" + ".tar"
    # Download small version of the libri-light
    try:
        with requests.get(url=SMALL_LIBRI_URL, verify=False, stream=True) as r:
            with open(DATA_ROOT / small_libri_filename, "wb") as f:
                r.raise_for_status()
                for chunk in tqdm(r.iter_content(chunk_size=1024 * 1024)):
                    if chunk:
                        f.write(chunk)
    except:
        logger.exception("Download failed.")
        raise
    finally:
        libri_volume.commit()

    logger.info("The downloading process is already done.")


vad_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(["soundfile", "numpy", "tqdm"])
    .add_local_python_source("src")
)
# Run VAD on the original Libri Light small (extracted)
@app.function(
    image=vad_image,
    volumes={DATA_ROOT: libri_volume},
    timeout=60 * MINUTES,
)
def cut_by_vad():
    logger.info("""
        Use Voice Actitivity Detection (VAD) from the metadata of
         each corresponding .flac file to shorten the result audio.
    """)
    from src.voice.cut_by_vad import cut

    EXTRACTED_LIBRI_DIR = DATA_ROOT / "small"
    VAD_LIBRI_OUTPUT = DATA_ROOT / "small-vad"
    cut(EXTRACTED_LIBRI_DIR, VAD_LIBRI_OUTPUT, n_process=8)


inspect_libri_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_sync()
    .uv_pip_install(["numpy", "tqdm"])
    .apt_install("ffmpeg")
    .add_local_file("src/voice/subsample.py", "/scripts/subsample.py")
    .add_local_dir("src/", remote_path="/src")
)
@app.function(
    image=inspect_libri_image,
    volumes={DATA_ROOT: libri_volume},
    timeout=60 * MINUTES
)
def inspect_libri():
    print("INSPECTING...")


@app.local_entrypoint()
def main():
    # Download data
    # download_libri_light.remote()
    cut_by_vad.remote()

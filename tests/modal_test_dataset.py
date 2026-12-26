import modal


app = modal.App("test-dataset")
libri_volume = modal.Volume.from_name("libri-light")
MINUTES = 60

# TESTING CONTAINTER IMAGE
image = (
    modal.Image.debian_slim(python_version="3.10")
    .uv_sync()
    .apt_install("ffmpeg")
    .add_local_dir(local_path="src/", remote_path="/root/src")
    .add_local_dir(local_path="tests/", remote_path="/root/tests")
)


@app.function(image=image, volumes={"/data": libri_volume}, timeout=300)
def test_dataset():
    import subprocess
    subprocess.run(["pytest", "-vs", "-k", "test_libri_data"], check=True, cwd="/root")


@app.function(image=image, volumes={"/data": libri_volume}, timeout=3 * MINUTES)
def test_dataloader_batch():
    import subprocess
    subprocess.run(["pytest", "-vs", "-k", "test_libri_data_batch"], check=True, cwd="/root")
import modal


app = modal.App("test-dataset")
libri_volume = modal.Volume.from_name("libri-light")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .uv_sync()
    .apt_install("ffmpeg")
    .add_local_dir(local_path="src/", remote_path="/root/src")
    .add_local_dir(local_path="tests/", remote_path="/root/tests")
)
@app.function(image=image, volumes={"/data": libri_volume}, timeout=300)
def run_test_dataset():
    import subprocess
    subprocess.run(["pytest", "-vs"], check=True, cwd="/root")
import modal


app = modal.App("training-simple-speech-model")

# Set up training container image for training our model
# on Modal's server remotely.
train_image = None

# Where we save model checkpoints and artifacts
train_volume = None

HOURS = 60

@app.function(
    image=train_image,
    gpu="A100",
    volumes=train_volume,
    timeout=3 * HOURS
)
def train(config):
    pass


@app.local_entrypoint()
def main():
    # write our training configuration here
    pass
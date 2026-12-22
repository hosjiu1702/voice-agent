from pathlib import Path
from dataclasses import dataclass
import modal
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.voice.dataset import LibriDataset


app = modal.App("training-simple-speech-model")
train_image = (
    modal.Image.debian_slim(python_version="3.10")
    .uv_sync()
)
DATA_ROOT = Path("/data")
libri_volume = modal.Volume.from_name("libri-light")
MINUTES = 60

@dataclass
class CONFIG:
    """ Training configuration """ 
    # Dataset config
    data_path: str | Path = "/data/librilight_100h.jsonl"

    # Training config
    batch_size: int = 32
    num_workers: int = 0
    
    # Model config
    max_length: int = 256
    padding_token: int = -1


@app.function(
    image=train_image,
    gpu="A100",
    volumes={DATA_ROOT: libri_volume},
    timeout=60 * MINUTES
)
def train(config):
    pass


@app.local_entrypoint()
def main():
    config = CONFIG() # training configuration

    dataset = LibriDataset(config.data_path)
    def _collate_fn(input_batch):
        MAX_LENGTH = config.max_length
        PADDING_TOKEN = config.padding_token

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=_collate_fn
    )
from typing import Iterable
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
import modal
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from src.voice.config import PROJECT_ROOT_PATH
from src.voice.dataset import LibriDataset
# from src.voice.model import GPT
from src.voice.models.gpt import GPT, GPTConfig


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
    epochs: int = 100
    lr: float = 5e-5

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
    # Initialize training configurations
    cfg = CONFIG()

    # Dataset preparation
    dataset = LibriDataset(cfg.data_path)
    def _collate_fn(batch):
        x, y = [], []
        batch = [torch.tensor(sample["tokens"]).flatten() for sample in batch]
        x = torch.stack(batch, dim=0)
        return x, y
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=_collate_fn
    )
    validation_dataloader: Iterable | None = None

    # Init model
    gpt_config = GPTConfig(
        block_size=1024,
        vocab_size=50304,
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.0
    )
    model = GPT(gpt_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    def _train_one_epoch(epoch_idx, tb_writer):
        """
        Iterate over a single epoch.
        It does two-fold work:
            - Print average loss after X training batches in terminal.
            - Write to Tensorboard.
        """
        running_loss = 0.0 # loss value on a single batch
        average_loss = 0.0 # loss value on N batches
        for idx, batch in enumerate(dataloader):
            x, y = batch[0], batch[1]
            output, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if idx % 5000 == 4999:
                average_loss = running_loss / 5000 # loss per batch
                print(f"Average loss at batch {idx + 1}: {average_loss}")
                steps = epoch_idx * len(dataloader) + (idx + 1)
                tb_writer.add_scalar("Training loss", average_loss, steps)
                running_loss = 0.

        return average_loss
    
    # Tensorboard configuration
    timestamp = datetime.now().strftime("%Y%m%d_%dH%M%S")
    tb_dir = PROJECT_ROOT_PATH / f"runs/MuLaw_AudioLM_{timestamp}"
    tb_writer = SummaryWriter(f"{PROJECT_ROOT_PATH}")

    curr_epoch = 0
    best_val_loss = float("inf")
    # Training Loop
    for epoch in cfg.epochs:
        model.train()
        # Calculate training loss per epoch + visualize train loss to Tensorboard.
        average_train_loss = _train_one_epoch(epoch, tb_writer)

        # Calculate validation loss.
        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for idx, batch in enumerate(validation_dataloader):
                # we take average over the batchs
                x, y = batch[0], batch[1]
                _, loss = model(x, y)
                running_loss += loss
        average_val_loss = running_loss / (idx + 1)

        # Print Train / Validation loss to terminal.
        print(f"[Loss] Train: {average_train_loss:.2f} \t Val: {average_val_loss:.2f}")

        # Train / Validation per epoch
        tb_writer.add_scalars(
            "Train / Validation",
            {"Train": average_train_loss, "Validation": average_val_loss},
            curr_epoch + 1
        )
        tb_writer.flush()

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": average_val_loss,
            "epoch": curr_epoch
        }
        model_name = "MuLaw_GPT"
        model_dir = Path("ckpts")
        save_dir = model_dir / model_name
        save_dir.mkdir(parents=True, exist_ok=True)

        # Overwrite model checkpoint after each epoch training
        torch.save(ckpt, save_dir / "last.pt")

        # Save model checkpoint when needed
        if average_val_loss < best_val_loss:
            save_dir = save_dir / "best.pt"
            torch.save(ckpt, save_dir)

        curr_epoch += 1
from pathlib import Path
from pprint import pprint
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.voice.dataset import LibriDataset


def test_libri_data(datafile: str | Path):
    import random

    libri_dataset = LibriDataset(datafile)
    num_samples = 5
    print("--- FIRST TEST ---")
    print(f"Print first {num_samples} samples:")
    pprint(libri_dataset.audio_chunks[:num_samples])

    print("--- SECOND TEST ---")
    print("Get a random sample:")
    random_idx = random.randint(0, len(libri_dataset) - 1)
    random_sample = libri_dataset[random_idx]
    assert isinstance(random_sample["tokens"], np.ndarray)
    assert isinstance(random_sample["audio_path"], str)
    print(f"This is our random sample: {random_sample}")


def test_libri_data_batch(datafile: str | Path):
    """ Check the output type and format of each PyTorch batch. """
    libri_dataset = LibriDataset(datafile)
    print("--- SANITY CHECK ---")

    def _my_collate_fn(batch):
        pprint(f"Before type casting: \n{batch}")
        tokens = [torch.tensor(e["tokens"]).flatten() for e in batch]
        pprint(f"After type casting: \n{tokens}")
        tokens = torch.stack(tokens, dim=0)
        print(f"FINAL SHAPE: {tokens.shape}")
        return tokens

    libri_dataloader = DataLoader(
        dataset=libri_dataset,
        batch_size=8,
        num_workers=0,
        collate_fn=_my_collate_fn,
    )
    batch = next(iter(libri_dataloader))
    pprint(f"batch: {batch}")
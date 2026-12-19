from pathlib import Path
from pprint import pprint
import numpy as np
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
from typing import Dict, List
import os
import json
from pathlib import Path

import torchaudio
from torch.utils.data import Dataset
import numpy as np
from tqdm import tqdm


class LibriDataset(Dataset):
    def __init__(
        self, datafile: str | Path, # this is place where save JSONL file from previous step
        do_tokenize: bool = True,
        # tokenizer: Union["mulaw", "neural"] = "mulaw"
    ):
        self.audio_chunks: List[Dict] = []
        self.datafile = datafile

        if do_tokenize:
            self.tokenizer = torchaudio.transforms.MuLawEncoding(512)
        else:
            raise RuntimeError("You must tokenize your audio data before it could be used.")

        # Read JSONL file line by line and load each audio file (output is (waveform, samplerate))
        # then tokenize it into discrete token using our tokenizer (e.g MuLawEncoding)
        with open(datafile, "r") as f:
            paths = [json.loads(line)["path"] for line in f]        
        tokenized_dir = Path("/data/features") #TODO: should not hard-code the /data
        os.makedirs(tokenized_dir, exist_ok=True)

        for path in tqdm(paths):
            waveform, _ = torchaudio.load(path, normalize=True)
            tokens = self.tokenizer(waveform)
            audio_fname = os.path.splitext(path.split("/")[-1])[0]
            # we create memory-mapping from a file to disk storage
            # using Numpy's memmap()
            filename = tokenized_dir / (audio_fname + ".bin")
            mmap_file = np.memmap(
                filename=filename,
                dtype=tokens.numpy().dtype,
                mode="w+", # if this file already exist then it just overwriting
                shape=tokens.shape
            )
            mmap_file[:] = tokens.numpy()
            mmap_file.flush() # write to disk
            # link this audio mmap file to predefined array for reading later
            self.audio_chunks.append({
                "filename": filename,
                "array_shape": tokens.shape,
                "audio_path": path
            })

    def __len__(self):
        return len(self.audio_chunks)

    def __getitem__(self, idx: int):
        item = dict()

        # reading audio tokens of the i-th chunk by loading from memmap file
        tokens = np.memmap(
            filename=self.audio_chunks[idx]["filename"],
            dtype=np.int64,
            mode="r",
            shape=self.audio_chunks[idx]["array_shape"]
        )
        item.update({
            "tokens": tokens,
            "audio_path": self.audio_chunks[idx]["audio_path"]
        })

        return item
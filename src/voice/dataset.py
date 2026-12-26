from typing import Dict, List
import os
import json
from pathlib import Path

import torchaudio
import torch
import torchaudio.transforms as T
from torch import Tensor
from torch.utils.data import Dataset
import numpy as np
from tqdm import tqdm


MAX_LEN = 1024 # TODO: turn this constant into a attribute of Tokenizer class
ORIGINAL_SR = 16000
NEW_SR = 8000

class LibriDataset(Dataset):
    def __init__(
        self, datafile: str | Path, # this is place where save JSONL file from previous step
        do_tokenize: bool = True,
        resample: bool = True,
        # tokenizer: Union["mulaw", "neural"] = "mulaw"
    ):
        self.audio_chunks: List[Dict] = []
        self.datafile = datafile
        if resample:
            self.resampler = T.Resample(orig_freq=ORIGINAL_SR, new_freq=NEW_SR)
        else:
            self.resampler = None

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

        for path in tqdm(paths[:10]): # TODO: optimize loading time and remove the constant number.
            waveform, _ = torchaudio.load(path, normalize=True)
            if self.resampler:
                waveform = self.resampler(waveform)

            def _truncate(tokens: Tensor, max_len: int = MAX_LEN) -> List[Tensor] | None:
                """ Truncate long chunks into smaller ones
                that based on the parameter `max_len` which is also
                the context length for downstream autoregressive language model.
                """
                output = []
                assert isinstance(tokens, Tensor)
                if tokens.shape[1] < max_len:
                    return None
                splited_tokens = torch.split(tokens, max_len, dim=1)
                output = [tokens for tokens in splited_tokens if tokens.shape[1] == MAX_LEN]
                return output

            tokens = self.tokenizer(waveform)
            tokens = _truncate(tokens, MAX_LEN)

            audio_fname = os.path.splitext(path.split("/")[-1])[0]
            # we create memory-mapping from a file to disk storage
            # using Numpy's memmap()
            filenames = [tokenized_dir / (audio_fname + "_" + str(idx)) for idx, _ in enumerate(tokens)]
            for f, t in zip(filenames, tokens):
                # tokens: [[t_1], [t_2] ... [t_n]]
                # t_i: tokens of each audio chunks that is splitted above.
                mmap_file = np.memmap(
                    filename=f,
                    dtype=t[0].numpy().dtype,
                    mode="w+", # if this file already exist then it just overwriting
                    shape=t.shape
                )
                mmap_file[:] = t.numpy()
                mmap_file.flush() # write to disk
                # link this audio mmap file to predefined array for reading later
                self.audio_chunks.append({
                    "filename": f,
                    "array_shape": t.shape,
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
            mode="r+",
            shape=self.audio_chunks[idx]["array_shape"]
        )
        item.update({
            "tokens": tokens,
            "audio_path": self.audio_chunks[idx]["audio_path"]
        })

        return item
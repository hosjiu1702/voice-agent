from abc import ABC
from src.voice.tokenizers.mu_law import MuLawEncoding
import torchaudio
from torch import Tensor


# class BaseTokenizer(ABC):
#     def __init__(self):
#         pass

#     def encode(self, x):
#         """ Tokenize your input into discrete tokens """
        

class Tokenizer:
    def __init__(self, tokenizer: str = "mu-law", quantization_levels: int = 256):
        if tokenizer == "mu-law":
            self.tokenizer = MuLawEncoding(quantization_levels)
        else:
            raise ValueError(f"{tokenizer} is not supported.")

        # We use torchaudio module for the mu-law decoding part because I am lazy.
        self.decoder = torchaudio.transforms.MuLawDecoding(quantization_levels)

    def encode(self, waveform: Tensor) -> Tensor:
        encoded_signal = self.tokenizer(waveform)
        return encoded_signal

    def decode(self, encoded_signal: Tensor) -> Tensor:
        decoded_signal = self.decoder(encoded_signal)
        return decoded_signal
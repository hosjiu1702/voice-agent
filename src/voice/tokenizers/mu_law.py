from typing import Union
from torch import Tensor
import torch
from src.voice.config import PROJECT_ROOT_PATH


class MuLawEncoding:
    def __init__(self, quantization_level: Union[int, Tensor] = 256):
        self.mu = quantization_level - 1

        if isinstance(self.mu, int):
            self.mu = torch.tensor(self.mu)

    def __call__(self, x: Tensor) -> Tensor:
        self.mu = self.mu.to(dtype=x.dtype, device=x.device)

        # compression
        # NOTE: should use torch.log1p(x) rather than torch.log(1 + x) for better accuracy
        out = torch.log1p(self.mu * torch.abs(x)) / torch.log1p(self.mu)
        out *= torch.sign(x)

        # shift and scale
        # we intentionally map the range of input values from [-1; 1] to [0; mu]
        out = ((out + 1.) / 2.) * self.mu

        # quantize by floor rounding
        out = torch.floor(out + 0.5)
        out = out.to(dtype=torch.int64)

        return out


def sanity_test():
    import torchaudio

    # Load audio test file
    waveform, _ = torchaudio.load(PROJECT_ROOT_PATH / "tests" / "dummy_audio_noisy.wav")
    print(f"Input waveform: {waveform}")

    # Get mu-law transformation
    QUANTIZATION_LEVEL = 256
    torch_encoder = torchaudio.transforms.MuLawEncoding(quantization_channels=QUANTIZATION_LEVEL)
    my_encoder = MuLawEncoding(quantization_level=QUANTIZATION_LEVEL)

    torch_encoded = torch_encoder(waveform)
    my_encoded = my_encoder(waveform)

    print(f"TorchAudio output: {torch_encoded}, dtype: {torch_encoded.dtype}")
    print(f"MyEncoder output: {my_encoded}, dtype: {my_encoded.dtype}")
    assert torch.equal(torch_encoded, my_encoded)


if __name__ == "__main__":
    sanity_test()
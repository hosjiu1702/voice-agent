# voice-agent

An experimental **audio language model**: a GPT-2 style, decoder-only transformer that learns to predict speech one audio token at a time. Raw waveforms are turned into discrete tokens with **μ-law companding**, so no neural audio codec is needed.

> **Status: work in progress.** The data pipeline and tokenizer are being built. The training loop is still a placeholder, and there are no trained checkpoints or audio samples yet.

## How it works

<p align="center">
  <img src="assets/architecture.svg" alt="Data preparation and μ-law tokenization, the autoregressive decoder, and audio generation" width="100%">
</p>

The design follows the autoregressive idea of WaveNet (μ-law sample prediction) with a transformer decoder in place of dilated convolutions, the kind of model AudioLM uses over audio tokens.

1. **Data:** speech comes from [Libri-Light](https://github.com/facebookresearch/libri-light) (the `small` subset). Voice activity detection metadata is used to remove silence and cut recordings into chunks of about 30 seconds.
2. **Tokenizer:** μ-law companding compresses each sample's amplitude logarithmically, then quantizes it into a fixed number of levels. Each sample becomes one token.
3. **Model:** a causal transformer is trained to predict the next audio token, in the same way a text language model predicts the next word.

The long-term goal is a language-model-based speech generator, inspired by [WaveNet](https://arxiv.org/abs/1609.03499) and [AudioLM](https://arxiv.org/abs/2209.03143).

## Roadmap

- [x] Download Libri-Light to a Modal Volume
- [x] Cut audio using VAD metadata
- [x] μ-law encoder
- [x] Browser UI for listening to the data
- [ ] Dataset and tokenization pipeline (in progress)
- [ ] Training loop
- [ ] Audio generation and evaluation

## Getting started

You need Python 3.10+, [uv](https://docs.astral.sh/uv/) and a [Modal](https://modal.com) account. Data processing and training run on Modal.

```bash
uv sync
uv run modal setup     # first time only
uv run mu_law_test     # check the μ-law encoder against torchaudio
```

### Prepare the data

```bash
# 1. Download the Libri-Light small subset (about 35 GB)
uv run modal run src/voice/prepare_libri_data.py::download_libri_light

# 2. Extract the archive
uv run modal run src/voice/audio_browser.py::extract

# 3. Cut the audio with VAD
uv run modal run src/voice/prepare_libri_data.py::cut_by_vad
```

`src/voice/subsample.py` builds a JSONL file list for a given number of hours (it requires `ffprobe`):

```bash
uv run python src/voice/subsample.py <audio_dir> --target-hours 100
```

The dataset test expects this list at `/data/librilight_100h.jsonl` in the `libri-light` volume:

```bash
make test-dataset
```

### Listen to the data

```bash
uv run modal serve src/voice/audio_browser.py
```

## Project structure

```
src/voice/
├── tokenizers/mu_law.py    # μ-law encoder
├── tokenize.py             # encode/decode wrapper
├── model.py                # GPT model (from litGPT)
├── dataset.py              # LibriDataset: audio to memory-mapped tokens
├── train.py                # Modal training entrypoint (placeholder)
├── prepare_libri_data.py   # download and preprocessing jobs
├── cut_by_vad.py           # VAD-based audio cutting
├── subsample.py            # build a subset of N hours
├── audio_browser.py        # Gradio app to browse the audio
└── config.py               # paths and logging
tests/                      # dataset tests
notes/                      # research and reading notes
```

## Acknowledgements

- [litGPT](https://github.com/Lightning-AI/litgpt) (Apache 2.0), [nanoGPT](https://github.com/karpathy/nanoGPT): model implementation
- [Libri-Light](https://github.com/facebookresearch/libri-light): dataset and VAD cutting script
- [nanoGPTaudio](https://github.com/kyutai-labs/nanoGPTaudio): subsampling script

![Gece](https://raw.githubusercontent.com/baranylcn/gece-tts/main/assets/banner.png)

# Gece

[![ci](https://github.com/baranylcn/gece-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/baranylcn/gece-tts/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gece)](https://pypi.org/project/gece/)
[![Model](https://img.shields.io/badge/model-Gece--1-blue)](https://huggingface.co/baranyalcin/Gece-1)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/baranylcn/gece-tts/blob/main/LICENSE)

Small single-voice Turkish text to speech that runs on a CPU.

- 9.8M parameters, about 40 MB
- 48 kHz audio
- About 5x faster than real time on a laptop CPU with 2 threads
- Runs on ONNX Runtime, without PyTorch or a GPU

## Installation

```bash
pip install gece
```

Python 3.11 or newer. The model is downloaded from [Hugging Face](https://huggingface.co/baranyalcin/Gece-1) on
first use and cached; after that, no network connection is needed.

## Command line

```bash
gece "Merhaba, ben Gece." -o merhaba.wav
gece -f metin.txt -o kitap.wav
```

| Option | Meaning | Default |
|---|---|---|
| `-o`, `--output` | WAV file to write | `speech.wav` |
| `-f`, `--file` | Read the text from a UTF-8 file | |
| `--speed` | Above 1 talks faster | `1.0` |
| `--seed` | Another seed gives another reading | `0` |
| `--threads` | CPU threads | `2` |
| `--model-dir` | Local copy of the model's `onnx` folder | downloaded |

## Python

```python
from gece import Gece

tts = Gece()
tts.save("Bugün hava çok güzel.", "hava.wav")
```

To get the samples instead of a file:

```python
from gece import SAMPLE_RATE, Gece

audio = Gece().synthesize("Toplantı saat 14.30'da başlayacak.", speed=1.1)  # float32 NumPy array
```

Create one `Gece` and reuse it: loading the model is the slow part.

## Text

Write ordinary Turkish. Numbers, dates, money and abbreviations are spelled out, missing circumflexes are restored
where they change pronunciation, and long text is read in chunks.

## Model

[Gece-1](https://huggingface.co/baranyalcin/Gece-1) is a flow matching acoustic model with a HiFi-GAN style decoder.
Benchmarks, intended use and limitations are on its model card.

Please do not use it to deceive people, and say that the audio is synthetic where it matters.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pyright
pytest
```

## License

The code is licensed under [Apache-2.0](https://github.com/baranylcn/gece-tts/blob/main/LICENSE). The model is
licensed under CC BY 4.0. See [NOTICE](https://github.com/baranylcn/gece-tts/blob/main/NOTICE) for attributions.

from os import PathLike
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from gece.audio import SAMPLE_RATE, match_loudness, write_wav
from gece.chunks import split_sentences
from gece.download import download_model
from gece.model import OnnxModel
from gece.text import Frontend

_PAUSE = np.zeros(SAMPLE_RATE // 5, np.float32)


class Gece:
    """Turkish text to 48 kHz mono speech, on the CPU."""

    def __init__(self, model_dir: str | PathLike[str] | None = None, *, threads: int | None = None) -> None:
        """Without `model_dir`, the model is downloaded from Hugging Face on first use and cached."""
        self._model = OnnxModel(Path(model_dir) if model_dir else download_model(), threads)
        self._frontend = Frontend()

    def synthesize(self, text: str, *, speed: float = 1.0, seed: int = 0) -> NDArray[np.float32]:
        """Samples in [-1, 1]; empty if the text has nothing to read. `speed` above 1 talks faster."""
        if not speed > 0:
            raise ValueError(f"speed must be positive, got {speed}")
        parts: list[NDArray[np.float32]] = []
        for sentence in split_sentences(text):
            audio = self._model(self._frontend(sentence), speed=speed, seed=seed)
            if audio.size:
                parts += [match_loudness(audio), _PAUSE]
        return np.concatenate(parts[:-1]) if parts else np.zeros(0, np.float32)

    def save(self, text: str, path: str | PathLike[str], *, speed: float = 1.0, seed: int = 0) -> Path:
        """Synthesize `text` into a 16-bit WAV file and return its path."""
        path = Path(path)
        write_wav(path, self.synthesize(text, speed=speed, seed=seed))
        return path

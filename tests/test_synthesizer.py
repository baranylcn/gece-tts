import wave
from pathlib import Path

import numpy as np
import pytest

from gece import SAMPLE_RATE, Gece


def test_text_becomes_audio(model_dir: Path) -> None:
    audio = Gece(model_dir).synthesize("Merhaba dünya.")
    assert audio.dtype == np.float32 and audio.ndim == 1 and audio.size > 0
    assert np.abs(audio).max() <= 1


def test_speed_shortens_the_audio(model_dir: Path) -> None:
    tts = Gece(model_dir)
    assert tts.synthesize("Merhaba dünya.", speed=2.0).size < tts.synthesize("Merhaba dünya.").size


def test_text_with_nothing_to_read_gives_no_audio(model_dir: Path) -> None:
    tts = Gece(model_dir)
    assert tts.synthesize("").size == 0
    assert tts.synthesize("\u202e \x00").size == 0


@pytest.mark.parametrize("speed", [0.0, -1.0, float("nan")])
def test_speed_must_be_positive(model_dir: Path, speed: float) -> None:
    with pytest.raises(ValueError, match="speed"):
        Gece(model_dir).synthesize("Merhaba", speed=speed)


def test_save_writes_a_wav_file(model_dir: Path, tmp_path: Path) -> None:
    path = Gece(model_dir).save("Merhaba dünya.", tmp_path / "out.wav")
    with wave.open(str(path)) as f:
        assert f.getframerate() == SAMPLE_RATE and f.getnframes() > 0

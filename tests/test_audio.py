import wave
from pathlib import Path

import numpy as np

from gece.audio import SAMPLE_RATE, match_loudness, write_wav


def test_chunks_are_brought_to_one_loudness() -> None:
    tone = np.sin(np.arange(SAMPLE_RATE) / 20).astype(np.float32)
    quiet, loud = match_loudness(0.02 * tone), match_loudness(0.5 * tone)
    assert np.allclose(np.abs(quiet).max(), np.abs(loud).max(), rtol=1e-3)


def test_silence_is_left_alone() -> None:
    assert not match_loudness(np.zeros(4800, np.float32)).any()


def test_wav_is_16_bit_mono(tmp_path: Path) -> None:
    path = tmp_path / "new" / "a.wav"
    write_wav(path, np.array([0.0, 2.0, -2.0], np.float32))
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, SAMPLE_RATE)
        assert np.frombuffer(f.readframes(3), "<i2").tolist() == [0, 32767, -32767]

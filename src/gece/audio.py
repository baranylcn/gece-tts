import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SAMPLE_RATE = 48000


def match_loudness(audio: NDArray[np.float32], target_db: float = -24.0) -> NDArray[np.float32]:
    """Bring the voiced part of a chunk to one level, so that chunks of one text do not jump in volume.

    The level is the RMS of the 50 ms frames within 20 dB of the loudest one. The peak stays below full scale.
    """
    frame = SAMPLE_RATE // 20
    frames = audio[: len(audio) // frame * frame].reshape(-1, frame)
    rms = np.sqrt((frames**2).mean(axis=1))
    if not len(rms) or rms.max() == 0:
        return audio
    level = float(np.sqrt((frames[rms > 0.1 * rms.max()] ** 2).mean()))
    gain = min(10 ** (target_db / 20) / level, 0.97 / float(np.abs(audio).max()))
    return (audio * gain).astype(np.float32)


def write_wav(path: Path, audio: NDArray[np.float32]) -> None:
    """16-bit mono."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())

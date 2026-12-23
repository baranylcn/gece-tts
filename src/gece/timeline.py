"""Places every output frame in a word, from the predicted duration of each letter.

A word owns its letters and the spaces and punctuation that follow it, so pauses belong to the word before them.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Words:
    cw: NDArray[np.int64]  # word of each letter
    wstart: NDArray[np.int64]  # first letter of that word
    n_words: int


def words(letters: str) -> Words:
    starts = [i for i, ch in enumerate(letters) if ch != " " and (i == 0 or letters[i - 1] == " ")] or [0]
    bounds = [0, *starts[1:], len(letters)]
    cw: list[int] = []
    wstart: list[int] = []
    for w, (a, b) in enumerate(pairwise(bounds)):
        cw += [w] * (b - a)
        wstart += [a] * (b - a)
    return Words(np.asarray(cw, np.int64), np.asarray(wstart, np.int64), len(bounds) - 1)


def word_frames(dur: NDArray[np.float32], cw: NDArray[np.int64], n_words: int) -> NDArray[np.int64]:
    """Whole frames per word, rounded on the running total so that the sum never drifts from the durations."""
    per_word = np.bincount(cw, weights=dur.astype(np.float64), minlength=n_words)
    ends = np.round(np.cumsum(per_word)).astype(np.int64)
    return np.maximum(np.diff(ends, prepend=0), 0)


def frame_timeline(counts: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Word of each frame and its position inside that word, in [0, 1)."""
    fw = np.repeat(np.arange(len(counts)), counts)
    start = (np.cumsum(counts) - counts)[fw]
    fp = (np.arange(len(fw)) - start) / counts[fw]
    return fw.astype(np.int64), fp.astype(np.float32)

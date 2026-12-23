import numpy as np

from gece.timeline import frame_timeline, word_frames, words


def test_pauses_belong_to_the_word_before_them() -> None:
    w = words("ab, cd")
    assert w.cw.tolist() == [0, 0, 0, 0, 1, 1]
    assert w.wstart.tolist() == [0, 0, 0, 0, 4, 4]


def test_word_frames_do_not_drift() -> None:
    dur = np.full(10, 0.3, np.float32)
    assert word_frames(dur, np.arange(10), 10).sum() == 3


def test_frame_positions_restart_at_every_word() -> None:
    fw, fp = frame_timeline(np.array([2, 0, 4]))
    assert fw.tolist() == [0, 0, 2, 2, 2, 2]
    assert fp.tolist() == [0.0, 0.5, 0.0, 0.25, 0.5, 0.75]

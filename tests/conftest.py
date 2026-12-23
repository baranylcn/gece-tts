import json
from pathlib import Path

import numpy as np
import pytest

import gece.model

LATENT_DIM = 4
SAMPLES_PER_FRAME = 1920


class FakeSession:
    """Stands in for an ONNX graph: the right output shapes, no network and no model files."""

    def __init__(self, path: Path, *args: object, **kwargs: object) -> None:
        self.name = Path(path).stem

    def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        if self.name == "text":
            batch, length = inputs["ids"].shape
            return [np.zeros((batch, length, 8), np.float32), np.ones((batch, length), np.float32)]
        if self.name == "condition":
            return [np.ones((1, inputs["fw"].shape[1], 8), np.float32)]
        if self.name == "velocity":
            return [np.zeros_like(inputs["x"])]
        frames = inputs["z"].shape[2]
        tone = 0.1 * np.sin(np.arange(frames * SAMPLES_PER_FRAME) / 20)
        return [tone.astype(np.float32)[None]]


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(gece.model.ort, "InferenceSession", FakeSession)
    meta = {
        "latent_dim": LATENT_DIM,
        "latent_mean": [0.0] * LATENT_DIM,
        "latent_std": [1.0] * LATENT_DIM,
        "steps": 2,
        "guidance": 2.0,
        "temperature": 0.6,
    }
    (tmp_path / "runtime.json").write_text(json.dumps(meta), encoding="utf-8")
    return tmp_path

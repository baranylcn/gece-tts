"""One chunk of letters to audio with ONNX Runtime and NumPy."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from gece.text import encode
from gece.timeline import frame_timeline, word_frames, words

MAX_LOG_DUR = 6.0
# More threads make these small graphs slower, not faster.
DEFAULT_THREADS = 2


class OnnxModel:
    def __init__(self, directory: Path, threads: int | None = None) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or DEFAULT_THREADS
        self.meta = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
        self.sessions = {
            name: ort.InferenceSession(directory / f"{name}.onnx", options, providers=["CPUExecutionProvider"])
            for name in ("text", "condition", "velocity", "decoder")
        }

    def _run(self, name: str, **inputs: NDArray) -> list[NDArray]:
        return self.sessions[name].run(None, inputs)  # type: ignore[return-value]

    def _sample(self, cond: NDArray, noise: NDArray) -> NDArray[np.float32]:
        """Solve the flow from noise to latents with the midpoint method and classifier-free guidance."""
        steps, guidance = self.meta["steps"], self.meta["guidance"]
        fmask = np.ones(noise.shape[:2], bool)
        empty = np.zeros_like(cond)

        def velocity(x: NDArray, c: NDArray, t: float) -> NDArray:
            return self._run("velocity", x=x, cond=c, t=np.full(1, t, np.float32), fmask=fmask)[0]

        def guided(x: NDArray, t: float) -> NDArray:
            unconditional = velocity(x, empty, t)
            return unconditional + guidance * (velocity(x, cond, t) - unconditional)

        # Starting from less than unit noise gives a cleaner voice.
        x = (noise * self.meta["temperature"]).astype(np.float32)
        dt = 1.0 / steps
        for k in range(steps):
            mid = (x + 0.5 * dt * guided(x, k * dt)).astype(np.float32)
            x = (x + dt * guided(mid, (k + 0.5) * dt)).astype(np.float32)
        mean = np.asarray(self.meta["latent_mean"], np.float32)
        std = np.asarray(self.meta["latent_std"], np.float32)
        return (x * std + mean).astype(np.float32)

    def __call__(self, letters: str, *, speed: float, seed: int) -> NDArray[np.float32]:
        silence = np.zeros(0, np.float32)
        if not letters:
            return silence
        ids = np.asarray([encode(letters)], np.int64)
        mask = np.ones(ids.shape, bool)
        h, log_dur = self._run("text", ids=ids, mask=mask)
        dur = (np.maximum(np.expm1(np.minimum(log_dur, MAX_LOG_DUR)), 1e-3) / speed).astype(np.float32)
        w = words(letters)
        fw, fp = frame_timeline(word_frames(dur[0], w.cw, w.n_words))
        if len(fw) < 2:
            return silence
        cond = self._run(
            "condition", h=h, dur=dur, mask=mask, cw=w.cw[None], wstart=w.wstart[None], fw=fw[None], fp=fp[None]
        )[0]
        noise = np.random.default_rng(seed).standard_normal((1, len(fw), self.meta["latent_dim"]))
        latents = self._sample(cond, noise.astype(np.float32))
        return self._run("decoder", z=latents.transpose(0, 2, 1))[0][0]

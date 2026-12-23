from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "baranyalcin/Gece-1"
# A fixed commit: a given package version always produces the same voice, and works offline once downloaded.
REVISION = "363c4e7617fe7016908a3e94165d44ed0668b91e"
FILES = ("runtime.json", "text.onnx", "condition.onnx", "velocity.onnx", "decoder.onnx")


def download_model() -> Path:
    """Fetch the model from Hugging Face, or reuse the cached copy, and return its directory."""
    paths = [hf_hub_download(REPO_ID, f"onnx/{name}", revision=REVISION) for name in FILES]
    return Path(paths[0]).parent

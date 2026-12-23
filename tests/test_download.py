from pathlib import Path

import pytest

import gece.download


def test_model_files_come_from_one_fixed_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str]] = []

    def fake(repo_id: str, filename: str, *, revision: str) -> str:
        calls.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr(gece.download, "hf_hub_download", fake)
    assert gece.download.download_model() == tmp_path / "onnx"
    assert {(repo, revision) for repo, _, revision in calls} == {(gece.download.REPO_ID, gece.download.REVISION)}
    assert len(gece.download.REVISION) == 40
    assert [name for _, name, _ in calls] == [f"onnx/{name}" for name in gece.download.FILES]

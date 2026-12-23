import logging
from pathlib import Path

import pytest

from gece.cli import main


def test_speaks_text_into_a_file(model_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out.wav"
    main(["Merhaba dünya.", "-o", str(out), "--model-dir", str(model_dir)])
    assert out.stat().st_size > 44
    assert "out.wav" in capsys.readouterr().err


def test_reads_text_from_a_file(model_dir: Path, tmp_path: Path) -> None:
    text, out = tmp_path / "text.txt", tmp_path / "out.wav"
    text.write_text("Merhaba dünya.", encoding="utf-8-sig")
    main(["-f", str(text), "-o", str(out), "--model-dir", str(model_dir)])
    assert out.exists()


@pytest.mark.parametrize(
    "arguments", [[], [""], ["-f", "missing.txt"], ["Merhaba", "--speed", "0"], ["Merhaba", "-f", "a.txt"]]
)
def test_bad_input_exits_without_a_file(model_dir: Path, tmp_path: Path, arguments: list[str]) -> None:
    out = tmp_path / "out.wav"
    with pytest.raises(SystemExit) as error:
        main([*arguments, "-o", str(out), "--model-dir", str(model_dir)])
    assert error.value.code
    assert not out.exists()


def test_hugging_face_token_hint_is_hidden(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    logger = logging.getLogger("huggingface_hub.utils._http")
    logger.warning("You are sending unauthenticated requests to the HF Hub.")
    logger.warning("Retrying in 1s")
    assert [record.getMessage() for record in caplog.records] == ["Retrying in 1s"]

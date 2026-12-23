import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from gece import SAMPLE_RATE, Gece, __version__
from gece.audio import write_wav


def _positive(value: str) -> float:
    number = float(value)
    if not number > 0:
        raise argparse.ArgumentTypeError(f"must be positive: {value}")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gece", description="Speak Turkish text into a WAV file.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="text to speak")
    source.add_argument("-f", "--file", type=Path, help="read the text from a UTF-8 file")
    parser.add_argument("-o", "--output", type=Path, default=Path("speech.wav"), help="default: %(default)s")
    parser.add_argument("--speed", type=_positive, default=1.0, help="above 1 talks faster (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="another seed gives another reading")
    parser.add_argument("--threads", type=int, help="CPU threads (default: 2)")
    parser.add_argument("--model-dir", type=Path, help="use a local copy of the model instead of downloading it")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _not_token_hint(record: logging.LogRecord) -> bool:
    return "unauthenticated requests" not in record.getMessage()


def main(argv: Sequence[str] | None = None) -> None:
    # The model is public, so asking users for a Hugging Face token is only noise.
    logging.getLogger("huggingface_hub.utils._http").addFilter(_not_token_hint)
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        text = args.text if args.file is None else args.file.read_text(encoding="utf-8-sig")
        audio = Gece(args.model_dir, threads=args.threads).synthesize(text, speed=args.speed, seed=args.seed)
        if not audio.size:
            parser.exit(1, "gece: nothing to speak\n")
        write_wav(args.output, audio)
    except (OSError, UnicodeError) as error:
        parser.exit(1, f"gece: {error}\n")
    print(f"{args.output}: {len(audio) / SAMPLE_RATE:.1f} s", file=sys.stderr)

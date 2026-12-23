"""The model has only heard clips a few seconds long, so short sentences are read together and long ones are cut."""

import re

_SENTENCE = re.compile(r"(?<=[.!?…])\s+(?=[^\W\d_a-zçğıöşü]|[\"'“(])|\n+")


def split_sentences(text: str, max_chars: int = 220, min_chars: int = 60) -> list[str]:
    out: list[str] = []
    for sentence in _SENTENCE.split(text):
        sentence = sentence.strip()
        while len(sentence) > max_chars:
            cut = max(sentence.rfind(", ", 0, max_chars), sentence.rfind("; ", 0, max_chars))
            cut = cut + 1 if cut > 0 else sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            out.append(sentence)
    return _join_short(out, max_chars, min_chars)


def _join_short(parts: list[str], max_chars: int, min_chars: int) -> list[str]:
    out: list[str] = []
    for part in parts:
        if out and min(len(out[-1]), len(part)) < min_chars and len(out[-1]) + 1 + len(part) <= max_chars:
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out

"""Turns written Turkish into the letters the model reads."""

import re

from normalizer_tr import Hint, Normalizer

from gece.text.alphabet import clean, encode, to_alphabet, turkish_lower
from gece.text.circumflex import restore

__all__ = ["Frontend", "encode"]

# "3. kat", "1. Dünya Savaşı", "2. 3. ve 4.": a number and a period followed by a word or another ordinal.
# Numbers inside dates and amounts (15.10.2026, 1.250.000) or at the end of a line are left alone.
_ORDINAL = re.compile(r"(?<![\d.,:])\d+\.(?=[ \t]+(?:[^\W\d_]|\d+\.))")
_POLICY = "fallback"


class Frontend:
    def __init__(self) -> None:
        self._normalizer = Normalizer()

    def __call__(self, text: str) -> str:
        text = clean(text)
        if not text.strip():
            return ""
        text = _ORDINAL.sub(self._ordinal, text)
        return to_alphabet(restore(turkish_lower(self._normalize(text))))

    def _ordinal(self, match: re.Match[str]) -> str:
        number = match.group()
        try:
            hints = [Hint(0, len(number), "ordinal")]
            return self._normalizer.normalize(number, ambiguity_policy=_POLICY, hints=hints).normalized_text
        except Exception:
            return number

    def _normalize(self, text: str) -> str:
        try:
            return self._normalizer.normalize(text, ambiguity_policy=_POLICY).normalized_text
        except Exception:  # better to read the raw words than to lose the sentence
            return text

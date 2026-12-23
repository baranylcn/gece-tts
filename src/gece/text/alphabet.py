import re
import unicodedata

PAD, UNK = "<pad>", "<unk>"
PUNCTUATION = " !\"%&'(),-./:;?"
# The circumflex is part of the alphabet because it changes pronunciation (kar / kâr, hala / hâlâ).
LETTERS = "abcdefghijklmnopqrstuvwxyzçğıöşüâîû"
# Order matters: a symbol's position is the id the model was trained with.
SYMBOLS: tuple[str, ...] = (PAD, UNK, *PUNCTUATION, *LETTERS)
STOI: dict[str, int] = {s: i for i, s in enumerate(SYMBOLS)}
UNK_ID = STOI[UNK]

_KEEP_ACCENT = frozenset("çğıöşüâîûÇĞİÖŞÜÂÎÛ")
_TYPOGRAPHY = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "ʼ": "'",
        "´": "'",
        "`": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
    }
)
_UNSAFE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_SPACES = re.compile(r"\s+")


def turkish_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def clean(text: str) -> str:
    """Compose characters (NFC) and drop control characters, bidirectional marks and invalid UTF-8."""
    return _UNSAFE.sub(" ", unicodedata.normalize("NFC", text.encode("utf-8", "ignore").decode("utf-8")))


def to_alphabet(text: str) -> str:
    """Lowercase, strip accents the alphabet lacks (é to e) and drop anything else that cannot be read."""
    out: list[str] = []
    for ch in turkish_lower(text.translate(_TYPOGRAPHY)):
        plain = (
            ch
            if ch in _KEEP_ACCENT
            else "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        )
        out.append(plain if plain and all(c in STOI for c in plain) else " ")
    return _SPACES.sub(" ", "".join(out)).strip()


def encode(letters: str) -> list[int]:
    return [STOI.get(ch, UNK_ID) for ch in letters]

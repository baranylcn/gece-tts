import pytest

from gece.text import Frontend, encode
from gece.text.alphabet import SYMBOLS, UNK_ID, to_alphabet, turkish_lower
from gece.text.circumflex import restore


@pytest.fixture(scope="module")
def frontend() -> Frontend:
    return Frontend()


def test_symbol_ids_match_the_model() -> None:
    assert len(SYMBOLS) == 52
    assert (SYMBOLS.index(" "), SYMBOLS.index("a"), SYMBOLS.index("û")) == (2, 17, 51)


def test_turkish_lowercase_keeps_dotted_and_dotless_i() -> None:
    assert turkish_lower("IİÇĞ") == "ıiçğ"


def test_alphabet_strips_foreign_accents_and_drops_the_unreadable() -> None:
    assert to_alphabet("Café  “Â”  €") == 'cafe "â"'


def test_circumflex_is_restored_from_context() -> None:
    assert restore("şirketin karı hala artıyor") == "şirketin kârı hâlâ artıyor"
    assert restore("dağlara kar yağdı") == "dağlara kar yağdı"
    assert restore("halam ve amca kızı hala") == "halam ve amca kızı hala"


def test_numbers_are_spelled_out(frontend: Frontend) -> None:
    assert frontend("3 elma") == "üç elma"
    assert frontend("3. kat") == "üçüncü kat"


@pytest.mark.parametrize("text", ["", "   ", "€€€", "\x00\u202e", "1" * 500])
def test_frontend_never_raises(frontend: Frontend, text: str) -> None:
    assert isinstance(frontend(text), str)


def test_unknown_symbols_encode_as_unknown() -> None:
    assert encode("a€")[1] == UNK_ID

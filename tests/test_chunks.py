from gece.chunks import split_sentences


def test_sentences_are_split_but_ordinals_are_not() -> None:
    assert split_sentences("Bir. İki! Saat 3. katta.\nÜç", min_chars=0) == ["Bir.", "İki!", "Saat 3. katta.", "Üç"]


def test_short_sentences_are_read_together() -> None:
    assert split_sentences("Selam! Ben Gece. Nasılsın?") == ["Selam! Ben Gece. Nasılsın?"]


def test_long_sentences_are_cut() -> None:
    assert all(len(s) <= 20 for s in split_sentences("uzun bir cümle, " * 10, max_chars=20))

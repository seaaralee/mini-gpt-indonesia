"""Pengujian CharTokenizer di src/data.py.

Jalankan dari root repo:
    python -m pytest src/test_data.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CharTokenizer


def test_min_freq_empat_dan_lima():
    """Karakter berfrekuensi 4 menjadi <unk>; frekuensi 5 tetap masuk vocab."""
    teks_training = "aaaa" + "b" * 5
    tokenizer = CharTokenizer(teks_training, min_freq=5)

    assert "a" not in tokenizer.stoi
    assert "b" in tokenizer.stoi

    assert tokenizer.encode("a") == [tokenizer.stoi["<unk>"]]
    assert tokenizer.encode("b") == [tokenizer.stoi["b"]]


def test_round_trip_save_load_dan_karakter_asing(tmp_path):
    teks_training = ("Indonesia 12345! " * 20)
    tokenizer = CharTokenizer(teks_training, min_freq=5)

    teks_uji = "Indonesia 12345!"
    assert tokenizer.decode(tokenizer.encode(teks_uji)) == teks_uji

    assert tokenizer.encode("ß") == [tokenizer.stoi["<unk>"]]

    path_vocab = tmp_path / "vocab.json"
    tokenizer.save(path_vocab)
    tokenizer_loaded = CharTokenizer.load(path_vocab)

    assert tokenizer_loaded.itos == tokenizer.itos
    assert tokenizer_loaded.stoi == tokenizer.stoi
    assert tokenizer_loaded.vocab_size == tokenizer.vocab_size

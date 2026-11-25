"""Pengujian CharTokenizer di src/data.py.

Jalankan dari root repo:
    python -m pytest src/test_data.py -v
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import GPTConfig, TrainConfig
from data import CharTokenizer, get_batch, load_text, prepare_data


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


def test_prepare_data_dan_get_batch_dummy():
    train_text = "a" * 150 + "b" * 150
    karakter_val = "Z"
    teks_dummy = train_text + karakter_val * 30

    train_config = TrainConfig(
        batch_size=4,
        seed=42,
        device="cpu",
    )
    model_config = GPTConfig(
        vocab_size=0,
        block_size=8,
        n_layer=1,
        n_head=1,
        n_embd=4,
    )

    tokenizer = prepare_data(teks_dummy, train_config, model_config, val_fraction=0.1)

    # Z hanya ada di val, jadi tidak boleh dimuat oleh vocab berbasis train.
    assert "Z" not in tokenizer.stoi

    x, y = get_batch("train")

    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert bool(torch.all(x < tokenizer.vocab_size))
    assert bool(torch.all(y < tokenizer.vocab_size))

    x_val, y_val = get_batch("val")
    assert x_val.shape == y_val.shape == (4, 8)
    assert torch.equal(y_val[:, :-1], x_val[:, 1:])
    assert bool(torch.all(x_val < tokenizer.vocab_size))
    assert bool(torch.all(y_val < tokenizer.vocab_size))


def test_generator_val_tidak_mengubah_urutan_train():
    teks_dummy = "a" * 150 + "b" * 150 + "Z" * 30
    train_config = TrainConfig(batch_size=4, seed=123, device="cpu")
    model_config = GPTConfig(vocab_size=0, block_size=8, n_head=1, n_embd=4)

    prepare_data(teks_dummy, train_config, model_config, val_fraction=0.1)
    train_pertama, _ = get_batch("train")

    prepare_data(teks_dummy, train_config, model_config, val_fraction=0.1)
    get_batch("val")
    train_dengan_val, _ = get_batch("train")

    assert torch.equal(train_pertama, train_dengan_val)


def test_load_text_mengabaikan_artikel_kosong(monkeypatch):
    import datasets

    rows = iter([
        {"text": "Artikel satu"},
        {"text": "   "},
        {"text": "Artikel dua"},
        {"text": "Artikel tiga"},
    ])

    def dummy_load_dataset(*args, **kwargs):
        assert kwargs["streaming"] is True
        assert kwargs["revision"] == "dummy-revision"
        return rows

    monkeypatch.setattr(datasets, "load_dataset", dummy_load_dataset)

    teks = load_text(num_articles=3, revision="dummy-revision")

    assert "Artikel satu" in teks
    assert "Artikel dua" in teks
    assert "Artikel tiga" in teks

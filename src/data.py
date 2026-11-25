"""Pemrosesan data untuk proyek Mini-GPT Bahasa Indonesia."""

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Union

import torch

try:
    from .config import GPTConfig, TrainConfig
except ImportError:
    from config import GPTConfig, TrainConfig


def load_text(num_articles: int, revision: str) -> str:
    """Memuat N artikel pertama dan menggabungkan kolom ``text`` menjadi satu string."""
    if not isinstance(num_articles, int) or isinstance(num_articles, bool):
        raise TypeError("num_articles harus bertipe integer")
    if num_articles <= 0:
        raise ValueError("num_articles harus lebih besar dari 0")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision harus berupa commit hash yang tidak kosong")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Package 'datasets' belum terpasang. Jalankan: pip install datasets"
        ) from exc

    dataset = load_dataset(
        "indonesian-nlp/wikipedia-id",
        split="train",
        revision=revision,
        streaming=True,
    )

    artikel = []
    artikel_valid = 0
    for row in dataset:
        if artikel_valid >= num_articles:
            break

        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue

        baris_rapi = []
        for baris in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            baris = " ".join(baris.split())
            if baris:
                baris_rapi.append(baris)

        if baris_rapi:
            artikel.append("\n".join(baris_rapi))
            artikel_valid += 1

    if not artikel:
        raise ValueError("Tidak ada artikel teks yang dapat diproses")

    return "\n\n".join(artikel)


class CharTokenizer:
    """Tokenizer level karakter berbasis frekuensi.

    Karakter yang muncul minimal lima kali pada teks training masuk ke vocab.
    Karakter lain dan karakter asing saat encode dipetakan ke token ``<unk>``.
    """

    UNK = "<unk>"

    def __init__(self, text: str = "", min_freq: int = 5) -> None:
        if not isinstance(text, str):
            raise TypeError("text harus bertipe str")
        if not isinstance(min_freq, int) or isinstance(min_freq, bool):
            raise TypeError("min_freq harus bertipe integer")
        if min_freq <= 0:
            raise ValueError("min_freq harus lebih besar dari 0")

        self.min_freq = min_freq
        frequencies = Counter(text)
        characters = sorted(
            character
            for character, count in frequencies.items()
            if count >= min_freq
        )

        # Urutan ini deterministik: <unk> selalu mendapat ID 0.
        chars = [self.UNK] + characters
        self.itos = chars
        self.stoi = {character: index for index, character in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        """Jumlah token unik: satu <unk> ditambah karakter yang memenuhi ambang."""
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        """Mengubah teks menjadi ID; karakter tidak dikenal menjadi <unk>."""
        if not isinstance(text, str):
            raise TypeError("text harus bertipe str")
        unk_id = self.stoi[self.UNK]
        return [self.stoi.get(character, unk_id) for character in text]

    def decode(self, ids: Iterable[int]) -> str:
        """Mengubah ID menjadi teks; ID di luar vocab menjadi <unk>."""
        result = []
        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("setiap ID harus bertipe integer")
            if 0 <= token_id < len(self.itos):
                result.append(self.itos[token_id])
            else:
                result.append(self.UNK)
        return "".join(result)

    def save(self, path: Union[str, Path]) -> None:
        """Menyimpan konfigurasi vocab ke JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "unk": self.UNK,
            "min_freq": self.min_freq,
            "itos": self.itos,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CharTokenizer":
        """Memuat vocab JSON dan membangun kembali pemetaan karakter-ID."""
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))

        tokenizer = cls(text="", min_freq=int(payload.get("min_freq", 5)))
        itos = payload.get("itos")
        if not isinstance(itos, list):
            raise ValueError("Field 'itos' pada file vocab harus berupa list")

        unk = payload.get("unk", cls.UNK)
        if not isinstance(unk, str) or not unk:
            raise ValueError("Field 'unk' pada file vocab tidak valid")

        # Pastikan <unk> ada tepat sekali sebagai token ID 0.
        characters = [unk]
        for character in itos:
            if character != unk and character not in characters:
                characters.append(character)

        tokenizer.UNK = unk
        tokenizer.itos = characters
        tokenizer.stoi = {
            character: index
            for index, character in enumerate(characters)
        }
        return tokenizer


# Tensor disimpan di module level agar get_batch(split) tetap sederhana sesuai
# kontrak. Karakter dirender sebagai ID Long (int64), dengan bentuk 1D di sini.
train_data: torch.Tensor | None = None
val_data: torch.Tensor | None = None
_tokenizer: CharTokenizer | None = None
_batch_size = 64
_block_size = 128
_seed = 42
_device = "cpu"
_train_rng: torch.Generator | None = None
_val_rng: torch.Generator | None = None


def prepare_data(
    text: str,
    train_config: TrainConfig,
    model_config: GPTConfig,
    val_fraction: float = 0.1,
) -> CharTokenizer:
    """Membagi teks, membangun tokenizer dari train, dan menyimpan tensor 1D."""
    global train_data, val_data, _tokenizer
    global _batch_size, _block_size, _seed, _device, _train_rng, _val_rng

    if not isinstance(text, str):
        raise TypeError("text harus bertipe str")
    if not text:
        raise ValueError("text tidak boleh kosong")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction harus di antara 0 dan 1")

    train_chars = int(len(text) * (1.0 - val_fraction))
    train_chars = max(1, min(train_chars, len(text) - 1))

    train_text = text[:train_chars]
    val_text = text[train_chars:]

    tokenizer = CharTokenizer(train_text, min_freq=5)

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    new_train_data = torch.tensor(train_ids, dtype=torch.long)
    new_val_data = torch.tensor(val_ids, dtype=torch.long)

    block_size = model_config.block_size
    needed = block_size + 1
    if new_train_data.numel() < needed:
        raise ValueError(
            f"Data train terlalu pendek: {new_train_data.numel()} karakter, "
            f"minimal {needed} karakter untuk block_size={block_size}"
        )
    if new_val_data.numel() < needed:
        raise ValueError(
            f"Data val terlalu pendek: {new_val_data.numel()} karakter, "
            f"minimal {needed} karakter untuk block_size={block_size}"
        )

    seed = train_config.seed

    train_data = new_train_data
    val_data = new_val_data
    _tokenizer = tokenizer
    _batch_size = train_config.batch_size
    _block_size = block_size
    _seed = seed
    _device = train_config.device
    _train_rng = torch.Generator().manual_seed(seed)
    _val_rng = torch.Generator().manual_seed(seed + 1)

    return tokenizer


def get_batch(split: str):
    """Mengambil batch acak x,y dengan shape (B,T)."""
    if split not in ("train", "val"):
        raise ValueError("split harus 'train' atau 'val'")
    if train_data is None or val_data is None:
        raise RuntimeError("Data belum disiapkan. Panggil prepare_data(...) dahulu.")

    data = train_data if split == "train" else val_data
    rng = _train_rng if split == "train" else _val_rng
    if rng is None:
        raise RuntimeError("Data belum disiapkan. Panggil prepare_data(...) dahulu.")

    # B posisi start acak; rentang [0, len(data)-T-1].
    jumlah_start = data.numel() - _block_size
    starts = torch.randint(
        0,
        jumlah_start,
        (_batch_size,),
        dtype=torch.long,
        generator=rng,
        device=data.device,
    )

    # starts: (B,). arange(T): (T,), windows: (B,T).
    offsets = torch.arange(_block_size, dtype=torch.long, device=data.device)
    windows = starts[:, None] + offsets[None, :]

    # data[windows]: (B,T); data[windows + 1]: (B,T).
    x = data[windows]
    y = data[windows + 1]

    target_device = torch.device(_device)
    return x.to(target_device), y.to(target_device)

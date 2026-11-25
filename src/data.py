"""Pemrosesan data untuk proyek Mini-GPT Bahasa Indonesia."""

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Union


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
    for nomor, row in enumerate(dataset, start=1):
        if nomor > num_articles:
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

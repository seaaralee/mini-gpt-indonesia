"""Konfigurasi Mini-GPT: arsitektur model (GPTConfig) dan proses pelatihan (TrainConfig)."""

from dataclasses import dataclass, field
from typing import Optional


def _deteksi_device() -> str:
    """Pilih 'cuda' bila GPU tersedia, selain itu 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass
class GPTConfig:
    """Hyperparameter arsitektur model.

    vocab_size baru diketahui setelah tokenizer karakter dibangun dari data,
    jadi default 0 berarti "belum diisi". Isi dengan jumlah karakter unik
    sebelum membuat model, misalnya GPTConfig(vocab_size=tokenizer.vocab_size).
    """

    vocab_size: int = 0      # V, 0 = belum diisi
    block_size: int = 128    # T maksimum (panjang konteks)
    n_layer: int = 4         # jumlah Block Transformer
    n_head: int = 4          # H, jumlah head attention
    n_embd: int = 256        # C, dimensi embedding
    dropout: float = 0.1

    def __post_init__(self):
        if self.vocab_size < 0:
            raise ValueError(f"vocab_size tidak boleh negatif (dapat {self.vocab_size})")
        for nama in ("block_size", "n_layer", "n_head", "n_embd"):
            if getattr(self, nama) <= 0:
                raise ValueError(f"{nama} harus > 0 (dapat {getattr(self, nama)})")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) harus habis dibagi n_head ({self.n_head}) "
                f"agar setiap head mendapat ukuran hs = n_embd / n_head yang bulat"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout harus di rentang [0, 1) (dapat {self.dropout})")

    @property
    def head_size(self) -> int:
        """hs = C / H, dimensi tiap head attention."""
        return self.n_embd // self.n_head


@dataclass
class TrainConfig:
    """Hyperparameter pelatihan dan pengaturan data."""

    batch_size: int = 64            # B
    learning_rate: float = 3e-4     # untuk AdamW
    max_iters: int = 5000
    eval_interval: int = 250        # evaluasi loss setiap N iterasi
    eval_iters: int = 100           # jumlah batch untuk merata-ratakan loss evaluasi
    seed: int = 42
    device: str = field(default_factory=_deteksi_device)
    dataset_name: str = "indonesian-nlp/wikipedia-id"
    dataset_revision: Optional[str] = None  # None = versi terbaru; isi commit hash agar reprodusibel
    num_articles: int = 5000

    def __post_init__(self):
        for nama in ("batch_size", "max_iters", "eval_interval", "eval_iters", "num_articles"):
            if getattr(self, nama) <= 0:
                raise ValueError(f"{nama} harus > 0 (dapat {getattr(self, nama)})")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate harus > 0 (dapat {self.learning_rate})")


if __name__ == "__main__":
    model_cfg = GPTConfig()
    train_cfg = TrainConfig()
    print(model_cfg)
    print(train_cfg)
    print("head_size =", model_cfg.head_size)

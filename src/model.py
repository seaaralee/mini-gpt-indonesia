"""Komponen Mini-GPT (decoder-only Transformer) yang ditulis dari prinsip dasar.

Notasi shape: B = batch, T = panjang konteks (T <= block_size),
C = n_embd, hs = head_size.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """Satu head causal self-attention: (B, T, C) -> (B, T, head_size)."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        # Tiga proyeksi linear C -> hs, tanpa bias.
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Mask segitiga bawah (block_size, block_size): True = boleh dilihat, False = masa depan.
        # Buffer ikut pindah device lewat .to(device) dan bukan parameter, jadi tidak dilatih.
        # persistent=False: tidak disimpan di checkpoint karena selalu bisa dibuat ulang dari block_size.
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)),
            persistent=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape                                  # x: (B, T, C)

        k = self.key(x)                                    # (B, T, hs)
        q = self.query(x)                                  # (B, T, hs)
        v = self.value(x)                                  # (B, T, hs)

        # Skor kecocokan setiap query dengan setiap key, diskalakan 1/sqrt(hs).
        skor = q @ k.transpose(-2, -1)                     # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        skor = skor / math.sqrt(self.head_size)            # (B, T, T)

        # Tutup posisi masa depan (j > i) dengan -inf sebelum softmax.
        mask = self.tril[:T, :T]                           # (T, T), dipotong sesuai T saat ini
        skor = skor.masked_fill(~mask, float("-inf"))      # (B, T, T)

        bobot = F.softmax(skor, dim=-1)                    # (B, T, T), setiap baris berjumlah 1
        bobot = self.dropout(bobot)                        # (B, T, T)

        out = bobot @ v                                    # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out


class MultiHeadAttention(nn.Module):
    """H head causal self-attention paralel: (B, T, C) -> (B, T, C)."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) harus habis dibagi n_head ({n_head})")
        head_size = n_embd // n_head                       # hs = C / H
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)              # campur hasil antar head, C -> C
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Setiap head: (B, T, C) -> (B, T, hs). Ada H hasil.
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # H x (B, T, hs) -> (B, T, H*hs) = (B, T, C)
        out = self.proj(out)                                 # (B, T, C)
        out = self.dropout(out)                              # (B, T, C)
        return out


class FeedForward(nn.Module):
    """MLP per posisi: (B, T, C) -> (B, T, 4C) -> (B, T, C)."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # (B, T, C)  -> (B, T, 4C)
            nn.GELU(),                       # (B, T, 4C), non-linear
            nn.Linear(4 * n_embd, n_embd),   # (B, T, 4C) -> (B, T, C)
            nn.Dropout(dropout),             # (B, T, C)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Satu blok Transformer pre-LayerNorm: (B, T, C) -> (B, T, C)."""

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(
            config.n_embd, config.n_head, config.block_size, config.dropout
        )
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffwd = FeedForward(config.n_embd, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # komunikasi antar posisi, (B, T, C)
        x = x + self.ffwd(self.ln2(x))   # olah tiap posisi sendiri-sendiri, (B, T, C)
        return x


class GPT(nn.Module):
    """Mini-GPT decoder-only: idx (B, T) -> logits (B, T, V) dan loss."""

    def __init__(self, config):
        super().__init__()
        if config.vocab_size <= 0:
            raise ValueError(
                "config.vocab_size belum diisi. Isi dengan jumlah token dari tokenizer, "
                "mis. GPTConfig(vocab_size=tokenizer.vocab_size)"
            )
        self.config = config
        C = config.n_embd

        self.token_embedding = nn.Embedding(config.vocab_size, C)      # V -> C
        self.position_embedding = nn.Embedding(config.block_size, C)   # posisi 0..block_size-1 -> C
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(C)                                    # LayerNorm akhir (wajib di pre-LN)
        self.lm_head = nn.Linear(C, config.vocab_size)                 # C -> V

        self.apply(self._init_bobot)

    @staticmethod
    def _init_bobot(modul: nn.Module):
        """Bobot kecil N(0, 0.02) dan bias 0 agar logits awal mendekati nol."""
        if isinstance(modul, nn.Linear):
            nn.init.normal_(modul.weight, mean=0.0, std=0.02)
            if modul.bias is not None:
                nn.init.zeros_(modul.bias)
        elif isinstance(modul, nn.Embedding):
            nn.init.normal_(modul.weight, mean=0.0, std=0.02)
        # nn.LayerNorm dibiarkan default: weight = 1, bias = 0.

    def jumlah_parameter(self) -> int:
        """Jumlah semua parameter yang dilatih."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape                                               # idx: (B, T), LongTensor
        if T > self.config.block_size:
            raise ValueError(f"panjang input T={T} melebihi block_size={self.config.block_size}")

        tok = self.token_embedding(idx)                                # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, C)
        x = tok + pos                                                  # (B, T, C), pos di-broadcast ke B
        x = self.blocks(x)                                             # (B, T, C)
        x = self.ln_f(x)                                               # (B, T, C)
        logits = self.lm_head(x)                                       # (B, T, V)

        loss = None
        if targets is not None:
            V = logits.size(-1)
            # cross_entropy butuh (N, V) dan (N,), jadi B dan T diratakan menjadi N = B*T.
            # reshape (bukan view) agar targets hasil slicing yang non-contiguous tetap bisa dipakai.
            loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int = None) -> torch.Tensor:
        """Tambah max_new_tokens token ke idx (B, T) -> (B, T + max_new_tokens).

        Dropout dimatikan selama sampling, lalu mode model (train/eval) dikembalikan.
        """
        if temperature <= 0:
            raise ValueError(f"temperature harus > 0 (dapat {temperature})")
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k harus > 0 atau None (dapat {top_k})")

        mode_awal = self.training
        self.eval()
        try:
            idx = self._sampling(idx, max_new_tokens, temperature, top_k)
        finally:
            self.train(mode_awal)
        return idx

    def _sampling(self, idx: torch.Tensor, max_new_tokens: int,
                  temperature: float, top_k: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            # Model hanya punya position embedding untuk block_size posisi.
            idx_cond = idx[:, -self.config.block_size:]               # (B, T') dengan T' <= block_size
            logits, _ = self(idx_cond)                                 # (B, T', V)
            logits = logits[:, -1, :] / temperature                   # (B, V), hanya posisi terakhir

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                batas, _ = torch.topk(logits, k)                       # (B, k), urut menurun
                ambang = batas[:, -1].unsqueeze(-1)                    # (B, 1), nilai terbesar ke-k
                logits = logits.masked_fill(logits < ambang, float("-inf"))  # (B, V)

            probs = F.softmax(logits, dim=-1)                          # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)         # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)                    # (B, T + 1)
        return idx


if __name__ == "__main__":
    # Uji overfit 1 batch: model harus bisa menghafal satu batch kecil sampai loss ~ 0.
    # Jalankan dari root repo: python src/model.py
    import time

    from config import GPTConfig, TrainConfig

    train_cfg = TrainConfig()
    torch.manual_seed(train_cfg.seed)
    device = train_cfg.device

    # dropout=0: yang diuji adalah kemampuan menghafal, bukan regularisasi.
    cfg = GPTConfig(vocab_size=100, dropout=0.0)
    model = GPT(cfg).to(device)
    print(f"device = {device}, jumlah parameter = {model.jumlah_parameter():,}")

    # Satu batch acak, dibentuk seperti get_batch: y = x digeser 1 posisi.
    B, T = 8, cfg.block_size
    data = torch.randint(0, cfg.vocab_size, (B, T + 1), device=device)
    x, y = data[:, :-1], data[:, 1:]                                   # (B, T), (B, T)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    mulai = time.time()
    for it in range(301):
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % 50 == 0:
            print(f"iter {it:3d} | loss {loss.item():.4f}")
    print(f"selesai dalam {time.time() - mulai:.1f} detik "
          f"(loss awal seharusnya ~ ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.4f})")

"""Uji komponen src/model.py.

Jalankan dari root repo:
    python src/test_model.py
atau, bila pytest terpasang:
    python -m pytest src/test_model.py -v
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model  # noqa: E402
from config import GPTConfig  # noqa: E402
from model import GPT, Block, FeedForward, Head, MultiHeadAttention  # noqa: E402

N_EMBD, HEAD_SIZE, BLOCK_SIZE, DROPOUT = 256, 64, 128, 0.1


try:  # di pytest, test yang dilewati tampil sebagai SKIPPED, bukan FAILED
    import pytest
    Dilewati = pytest.skip.Exception
except ImportError:
    class Dilewati(Exception):
        """Dipakai bila komponen yang dibutuhkan test belum dibuat."""


def buat_head() -> Head:
    torch.manual_seed(42)
    head = Head(N_EMBD, HEAD_SIZE, BLOCK_SIZE, DROPOUT)
    head.eval()  # matikan dropout agar output deterministik
    return head


def test_head_shape():
    head = buat_head()
    for T in (BLOCK_SIZE, 10, 1):  # T penuh, T lebih pendek (seperti saat generate), T = 1
        x = torch.randn(2, T, N_EMBD)
        out = head(x)
        assert out.shape == (2, T, HEAD_SIZE), f"T={T}: shape {tuple(out.shape)}"


def test_head_mask_buffer():
    head = buat_head()
    nama_parameter = {n for n, _ in head.named_parameters()}
    assert "tril" not in nama_parameter, "mask tidak boleh menjadi parameter yang dilatih"
    assert "tril" in dict(head.named_buffers()), "mask harus terdaftar sebagai buffer"
    assert "tril" not in head.state_dict(), "mask tidak perlu ikut disimpan di checkpoint"
    assert head.tril.shape == (BLOCK_SIZE, BLOCK_SIZE) and head.tril.dtype == torch.bool


def test_head_causal_tidak_melihat_masa_depan():
    """Mengubah token di posisi t+1 tidak boleh mengubah output di posisi <= t."""
    head = buat_head()
    B, T = 2, 16
    x = torch.randn(B, T, N_EMBD)
    with torch.no_grad():
        out_asli = head(x)
        for t in range(T - 1):
            x_ubah = x.clone()
            x_ubah[:, t + 1, :] = torch.randn(B, N_EMBD)   # ganti token di posisi t+1 saja
            out_ubah = head(x_ubah)

            # Posisi 0..t harus identik.
            assert torch.allclose(out_asli[:, : t + 1], out_ubah[:, : t + 1], atol=1e-6), (
                f"kebocoran: output posisi <= {t} berubah saat token {t + 1} diubah"
            )
            # Posisi t+1 harus berubah; kalau tidak, test ini tidak menguji apa pun.
            assert not torch.allclose(out_asli[:, t + 1], out_ubah[:, t + 1]), (
                f"output posisi {t + 1} tidak berubah padahal tokennya diubah"
            )


def test_head_causal_semua_masa_depan():
    """Mengubah semua token t+1..T-1 sekaligus juga tidak memengaruhi posisi <= t."""
    head = buat_head()
    B, T, t = 2, 16, 7
    x = torch.randn(B, T, N_EMBD)
    x_ubah = x.clone()
    x_ubah[:, t + 1:, :] = torch.randn(B, T - t - 1, N_EMBD)
    with torch.no_grad():
        assert torch.allclose(head(x)[:, : t + 1], head(x_ubah)[:, : t + 1], atol=1e-6)


def buat_mha() -> MultiHeadAttention:
    torch.manual_seed(42)
    return MultiHeadAttention(N_EMBD, 4, BLOCK_SIZE, DROPOUT).eval()


def test_mha_shape_dan_parameter():
    mha = buat_mha()
    assert len(mha.heads) == 4 and all(h.head_size == N_EMBD // 4 for h in mha.heads)
    for T in (BLOCK_SIZE, 10, 1):
        x = torch.randn(2, T, N_EMBD)
        assert mha(x).shape == (2, T, N_EMBD), f"T={T}"
    # Q,K,V tiap head: 3 * C * hs, dikali H = 3C^2. Proyeksi: C*C + C.
    harapan = 3 * N_EMBD * N_EMBD + N_EMBD * N_EMBD + N_EMBD
    jumlah = sum(p.numel() for p in mha.parameters())
    assert jumlah == harapan, f"jumlah parameter {jumlah}, harapan {harapan}"


def test_mha_tolak_pembagian_tidak_bulat():
    try:
        MultiHeadAttention(250, 4, BLOCK_SIZE, DROPOUT)
    except ValueError:
        return
    raise AssertionError("MultiHeadAttention harus menolak n_embd yang tidak habis dibagi n_head")


def test_mha_causal():
    """Setelah head digabung dan diproyeksi, posisi <= t tetap tidak melihat t+1."""
    mha = buat_mha()
    B, T = 2, 16
    x = torch.randn(B, T, N_EMBD)
    with torch.no_grad():
        out_asli = mha(x)
        for t in range(T - 1):
            x_ubah = x.clone()
            x_ubah[:, t + 1, :] = torch.randn(B, N_EMBD)
            out_ubah = mha(x_ubah)
            assert torch.allclose(out_asli[:, : t + 1], out_ubah[:, : t + 1], atol=1e-6), (
                f"kebocoran: output posisi <= {t} berubah saat token {t + 1} diubah"
            )
            assert not torch.allclose(out_asli[:, t + 1], out_ubah[:, t + 1])


def test_feedforward_shape_dan_parameter():
    torch.manual_seed(42)
    ffwd = FeedForward(N_EMBD, DROPOUT).eval()
    x = torch.randn(2, 16, N_EMBD)
    assert ffwd(x).shape == (2, 16, N_EMBD)
    # Linear(C,4C): C*4C + 4C, Linear(4C,C): 4C*C + C
    harapan = 2 * (N_EMBD * 4 * N_EMBD) + 4 * N_EMBD + N_EMBD
    jumlah = sum(p.numel() for p in ffwd.parameters())
    assert jumlah == harapan, f"jumlah parameter {jumlah}, harapan {harapan}"


def test_feedforward_per_posisi():
    """FeedForward memproses tiap posisi terpisah: mengubah posisi lain tidak berpengaruh."""
    torch.manual_seed(42)
    ffwd = FeedForward(N_EMBD, DROPOUT).eval()
    x = torch.randn(2, 16, N_EMBD)
    x_ubah = x.clone()
    x_ubah[:, 5, :] = torch.randn(2, N_EMBD)
    with torch.no_grad():
        a, b = ffwd(x), ffwd(x_ubah)
    lain = [i for i in range(16) if i != 5]
    assert torch.allclose(a[:, lain], b[:, lain], atol=1e-6)
    assert not torch.allclose(a[:, 5], b[:, 5])


def buat_block() -> Block:
    if not hasattr(model, "MultiHeadAttention"):
        raise Dilewati("MultiHeadAttention (Bagian D) belum dibuat")
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=100, block_size=BLOCK_SIZE, n_head=4, n_embd=N_EMBD)
    return Block(cfg).eval()


def test_block_shape():
    block = buat_block()
    x = torch.randn(2, 16, N_EMBD)
    assert block(x).shape == (2, 16, N_EMBD)


def test_block_causal():
    """Block tetap causal: token t+1 tidak memengaruhi output posisi <= t."""
    block = buat_block()
    B, T, t = 2, 16, 7
    x = torch.randn(B, T, N_EMBD)
    x_ubah = x.clone()
    x_ubah[:, t + 1, :] = torch.randn(B, N_EMBD)
    with torch.no_grad():
        assert torch.allclose(block(x)[:, : t + 1], block(x_ubah)[:, : t + 1], atol=1e-5)


VOCAB = 100


def buat_gpt() -> GPT:
    if not hasattr(model, "MultiHeadAttention"):
        raise Dilewati("MultiHeadAttention (Bagian D) belum dibuat")
    torch.manual_seed(42)
    return GPT(GPTConfig(vocab_size=VOCAB)).eval()


def test_gpt_tolak_vocab_kosong():
    try:
        GPT(GPTConfig())  # vocab_size default 0
    except ValueError:
        return
    raise AssertionError("GPT harus menolak vocab_size = 0")


def test_gpt_shape_logits():
    gpt = buat_gpt()
    for T in (BLOCK_SIZE, 16):
        idx = torch.randint(0, VOCAB, (2, T))
        logits, loss = gpt(idx)
        assert logits.shape == (2, T, VOCAB), f"T={T}: shape {tuple(logits.shape)}"
        assert loss is None, "tanpa targets, loss harus None"


def test_gpt_tolak_input_terlalu_panjang():
    gpt = buat_gpt()
    try:
        gpt(torch.randint(0, VOCAB, (1, BLOCK_SIZE + 1)))
    except ValueError:
        return
    raise AssertionError("GPT harus menolak T > block_size")


def test_gpt_loss_awal_mendekati_ln_vocab():
    gpt = buat_gpt()
    idx = torch.randint(0, VOCAB, (8, 64))
    targets = torch.randint(0, VOCAB, (8, 64))
    with torch.no_grad():
        _, loss = gpt(idx, targets)
    harapan = math.log(VOCAB)  # ln(100) = 4.605
    print(f"          loss awal = {loss.item():.4f}, ln({VOCAB}) = {harapan:.4f}")
    assert abs(loss.item() - harapan) < 0.3, f"loss awal {loss.item():.4f} jauh dari {harapan:.4f}"


def test_gpt_causal_logits():
    """Sanity check wajib: token t+1..T tidak mengubah logits di posisi <= t."""
    gpt = buat_gpt()
    idx = torch.randint(0, VOCAB, (2, 32))
    with torch.no_grad():
        asli, _ = gpt(idx)
        for t in range(31):
            ubah = idx.clone()
            ubah[:, t + 1:] = torch.randint(0, VOCAB, (2, 31 - t))
            hasil, _ = gpt(ubah)
            assert torch.allclose(asli[:, : t + 1], hasil[:, : t + 1], atol=1e-5), (
                f"kebocoran: logits posisi <= {t} berubah saat token {t + 1}.. diubah"
            )


def test_gpt_targets_non_contiguous():
    """Pola get_batch yang umum: x = data[:, :-1], y = data[:, 1:] (y non-contiguous)."""
    gpt = buat_gpt()
    data = torch.randint(0, VOCAB, (2, 65))
    x, y = data[:, :-1], data[:, 1:]
    assert not y.is_contiguous()
    _, loss = gpt(x, y)
    assert loss is not None and torch.isfinite(loss)


def test_gpt_jumlah_parameter():
    gpt = buat_gpt()
    n = gpt.jumlah_parameter()
    print(f"          jumlah parameter = {n:,}")
    assert n == sum(p.numel() for p in gpt.parameters())
    assert 2_000_000 < n < 5_000_000, "baseline seharusnya sekitar 3-4 juta parameter"


def test_generate_panjang_output():
    gpt = buat_gpt()
    torch.manual_seed(0)
    for T_awal, n_baru in ((1, 20), (5, 150)):  # 5 + 150 > block_size: konteks harus dipotong
        idx = torch.randint(0, VOCAB, (3, T_awal))
        out = gpt.generate(idx, max_new_tokens=n_baru, temperature=0.8, top_k=10)
        assert out.shape == (3, T_awal + n_baru), f"shape {tuple(out.shape)}"
        assert torch.equal(out[:, :T_awal], idx), "prompt awal tidak boleh berubah"
        assert out.dtype == torch.long and 0 <= out.min() and out.max() < VOCAB


def test_generate_top_k_1_sama_dengan_argmax():
    """top_k=1 hanya menyisakan satu kandidat, jadi hasilnya = argmax (greedy)."""
    gpt = buat_gpt()
    idx = torch.randint(0, VOCAB, (2, 10))
    out = gpt.generate(idx, max_new_tokens=1, top_k=1)
    with torch.no_grad():
        logits, _ = gpt(idx)
    assert torch.equal(out[:, -1], logits[:, -1, :].argmax(dim=-1))


def test_generate_saat_mode_train():
    """generate mematikan dropout sendiri, lalu mengembalikan mode train."""
    gpt = buat_gpt()
    gpt.train()
    idx = torch.randint(0, VOCAB, (2, 4))
    torch.manual_seed(1)
    g1 = gpt.generate(idx, max_new_tokens=5, top_k=1)
    torch.manual_seed(2)
    g2 = gpt.generate(idx, max_new_tokens=5, top_k=1)
    assert torch.equal(g1, g2), "greedy harus deterministik walau model dalam mode train"
    assert gpt.training, "mode train harus dikembalikan setelah generate"


def test_generate_tolak_parameter_salah():
    gpt = buat_gpt()
    idx = torch.zeros((1, 1), dtype=torch.long)
    for kwargs in ({"temperature": 0}, {"top_k": 0}):
        try:
            gpt.generate(idx, max_new_tokens=1, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"generate harus menolak {kwargs}")


if __name__ == "__main__":
    tests = [
        test_head_shape,
        test_head_mask_buffer,
        test_head_causal_tidak_melihat_masa_depan,
        test_head_causal_semua_masa_depan,
        test_mha_shape_dan_parameter,
        test_mha_tolak_pembagian_tidak_bulat,
        test_mha_causal,
        test_feedforward_shape_dan_parameter,
        test_feedforward_per_posisi,
        test_block_shape,
        test_block_causal,
        test_gpt_tolak_vocab_kosong,
        test_gpt_shape_logits,
        test_gpt_tolak_input_terlalu_panjang,
        test_gpt_loss_awal_mendekati_ln_vocab,
        test_gpt_causal_logits,
        test_gpt_targets_non_contiguous,
        test_gpt_jumlah_parameter,
        test_generate_panjang_output,
        test_generate_top_k_1_sama_dengan_argmax,
        test_generate_saat_mode_train,
        test_generate_tolak_parameter_salah,
    ]
    lulus = dilewati = 0
    for fn in tests:
        try:
            fn()
            print(f"LULUS     {fn.__name__}")
            lulus += 1
        except Dilewati as alasan:
            print(f"DILEWATI  {fn.__name__}: {alasan}")
            dilewati += 1
    print(f"\n{lulus} lulus, {dilewati} dilewati, dari {len(tests)} test.")

# Arsitektur Model Mini-GPT

> Dokumen milik **Anggota 1 (Ketua / Prompt Engineer)**. Ini adalah "peta" yang diikuti semua anggota dan LLM.
> Jika ada perubahan arsitektur, ubah dokumen ini dulu, baru kodenya.

## 1. Gambaran Besar

Mini-GPT adalah **decoder-only Transformer**. Model membaca potongan teks lalu menebak **karakter/token berikutnya**. Saat generate, tebakan itu ditambahkan ke input dan prosesnya diulang.

```
 teks "Indonesia adala"
        │  tokenizer.encode
        ▼
 idx (B, T)                         ← angka token
        │
 Token Embedding (V → C)  +  Position Embedding (T → C)
        │
        ▼  x (B, T, C)
 ┌──────────── Blok Transformer ×  n_layer ────────────┐
 │  x = x + CausalMultiHeadAttention( LayerNorm(x) )    │
 │  x = x + FeedForward( LayerNorm(x) )                 │
 └──────────────────────────────────────────────────────┘
        │
 LayerNorm akhir
        │
 Linear head (C → V)
        ▼
 logits (B, T, V)  ──► cross-entropy dengan target (B, T)
                   ──► softmax + sampling saat generate
```

Keterangan simbol: **B** = batch size, **T** = panjang konteks (≤ `block_size`), **C** = `n_embd`, **V** = `vocab_size`, **H** = `n_head`, **hs** = `C / H` (ukuran tiap head).

## 2. Komponen yang Harus Dibangun

| # | Komponen | Input → Output | Poin penting | Boleh pakai |
|---|---|---|---|---|
| 1 | Tokenizer | `str` ↔ `list[int]` | Level karakter. Karakter langka (frekuensi kecil) → `<unk>`. Vocab disimpan ke file agar training & generate sama | Python murni |
| 2 | Token Embedding | `(B,T)` → `(B,T,C)` | Tabel vektor per token | `nn.Embedding` |
| 3 | Position Embedding | `(T)` → `(T,C)` | Learned, ukuran `block_size` | `nn.Embedding` |
| 4 | **Causal Self-Attention (1 head)** | `(B,T,C)` → `(B,T,hs)` | Q, K, V; skor `Q·Kᵀ / √hs`; **mask segitiga bawah** agar tidak melihat masa depan; softmax; dropout | `nn.Linear`, `torch.tril` |
| 5 | **Multi-Head Attention** | `(B,T,C)` → `(B,T,C)` | H head paralel, digabung (concat), lalu proyeksi `Linear(C,C)` | dibuat sendiri |
| 6 | FeedForward | `(B,T,C)` → `(B,T,C)` | `Linear(C,4C) → GELU → Linear(4C,C) → Dropout` | `nn.Linear`, `nn.GELU` |
| 7 | Blok Transformer | `(B,T,C)` → `(B,T,C)` | Pre-LayerNorm + **residual connection** di attention dan FFN | `nn.LayerNorm` |
| 8 | GPT | `(B,T)` → `(B,T,V)` + loss | Gabungan semua; loss = cross-entropy | `F.cross_entropy` |
| 9 | Generate | `(B,T)` → `(B,T+n)` | Potong konteks ke `block_size`, ambil logits terakhir, temperature, top-k, sampling | `torch.multinomial` |

**DILARANG:** `nn.Transformer`, `nn.TransformerDecoder`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, model/bobot pretrained, atau tokenizer pretrained.

## 3. Hyperparameter Awal (Baseline)

Ukurannya dibuat kecil supaya bisa dilatih di Google Colab (GPU T4) dalam ±15–30 menit.

| Parameter | Nilai awal | Keterangan |
|---|---|---|
| `block_size` | 128 | panjang konteks (karakter) |
| `n_layer` | 4 | jumlah blok Transformer |
| `n_head` | 4 | jumlah head attention |
| `n_embd` | 256 | dimensi embedding (harus habis dibagi `n_head`) |
| `dropout` | 0.1 | |
| `batch_size` | 64 | turunkan jika GPU kehabisan memori |
| `learning_rate` | 3e-4 | optimizer AdamW |
| `max_iters` | 5000 | |
| `eval_interval` | 250 | evaluasi val loss setiap N iterasi |
| `seed` | 42 | |
| Dataset | ±5.000 artikel `wikipedia-id`, split 90/10 | catat **revisi/commit hash** dataset |

Jumlah parameter ±3–4 juta. Eksperimen tuning (Anggota 3) mengubah nilai-nilai ini dan mencatatnya di `outputs/EKSPERIMEN.md`.

## 4. Struktur File `src/` & Kontrak Antar-Modul

**Kontrak** = nama fungsi dan bentuk data yang disepakati. Dengan kontrak ini, Anggota 2 (data) dan Anggota 1 (model) bisa bekerja **paralel** tanpa saling menunggu.

```
src/
├── config.py     ← Anggota 1
├── data.py       ← Anggota 2
├── model.py      ← Anggota 1
├── train.py      ← Anggota 3
└── generate.py   ← Anggota 3 / 4
```

| File | Wajib menyediakan |
|---|---|
| `config.py` | `GPTConfig` (vocab_size, block_size, n_layer, n_head, n_embd, dropout) dan `TrainConfig` (batch_size, learning_rate, max_iters, eval_interval, eval_iters, seed, device, dataset_revision, num_articles) dalam bentuk `@dataclass` |
| `data.py` | `CharTokenizer` dengan `encode(str) -> list[int]`, `decode(list[int]) -> str`, `vocab_size`, `save(path)`, `load(path)`. Fungsi `get_batch(split) -> (x, y)` dengan `x`, `y` bertipe `LongTensor (B, T)`, dan `y` = `x` digeser 1 posisi |
| `model.py` | `GPT(config)` dengan `forward(idx, targets=None) -> (logits (B,T,V), loss atau None)` dan `generate(idx, max_new_tokens, temperature=1.0, top_k=None) -> (B, T+max_new_tokens)` |
| `train.py` | Melatih model, mencetak train/val loss, menyimpan `outputs/checkpoints/ckpt.pt` (bobot + config + path vocab) dan grafik `outputs/run-XXX_loss.png` |
| `generate.py` | Memuat checkpoint + tokenizer, menerima prompt teks, lalu mencetak hasil generate |

## 5. Urutan Membangun Model (Tugas Anggota 1)

Setiap langkah minimal 1 prompt ke LLM. Jumlah sesi bebas: semua langkah boleh dalam 1 sesi, atau dipecah menjadi beberapa sesi. Semuanya tetap dicatat di log.

1. `config.py`: dataclass hyperparameter.
2. Satu head causal self-attention, lalu **uji shape** dan **uji mask**.
3. Multi-head attention.
4. FeedForward.
5. Blok Transformer (LayerNorm + residual).
6. Kelas `GPT` lengkap dengan loss.
7. Fungsi `generate`.
8. Integrasi dengan `data.py` milik Anggota 2 dan `train.py` milik Anggota 3.

## 6. Uji Kewarasan (Sanity Check) — Wajib Lulus Sebelum Training Panjang

| Uji | Hasil yang benar |
|---|---|
| Shape output | `logits.shape == (B, T, vocab_size)` |
| Loss awal | ≈ `ln(vocab_size)`; mis. vocab 100 → ≈ 4.6 |
| Causal mask | Mengubah token di posisi `t+1..T` **tidak** mengubah logits di posisi `≤ t` |
| Overfit 1 batch | Dilatih 200–500 iterasi pada 1 batch yang sama, loss turun mendekati 0 |
| Generate | Tidak error, panjang output = panjang input + `max_new_tokens` |

## 7. Target Hasil

- Grafik train & val loss menurun (dan val tidak naik drastis = tidak overfit berat).
- Perplexity validasi (`exp(val_loss)`) tercatat untuk setiap run.
- Teks hasil generate berbentuk kata-kata Bahasa Indonesia yang masuk akal, walaupun kalimatnya belum tentu bermakna.

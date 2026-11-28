# LOG INTERAKSI LLM - KELOMPOK [Nama Kelompok]

- **Tanggal Sesi:** 25/11/2026
- **Anggota & Peran:** Mutia Rani Zahra Meilani — Anggota 1, Prompt Engineer & Arsitektur Model
- **Cakupan Sesi:** Prompt Pembuka (aturan sesi); Bagian A `config.py`; Bagian B konsep attention; Bagian C kelas `Head`; Bagian E `FeedForward` & `Block`; Bagian F kelas `GPT` (prompt terkirim 2 kali); Bagian G `generate`; Bagian D `MultiHeadAttention` (dikerjakan setelah G); Review kritis `model.py` + perbaikan 1–4; Bagian I uji overfit 1 batch. Tidak ada prompt berlabel "Bagian H".
- **LLM yang Dipakai:** Claude (Claude app)
- **Branch / Commit:** 
- **File yang Dibuat/Diubah:** `src/config.py`, `src/model.py`, `src/test_model.py`, `logs/2026-11-25_02_config-dan-model.md`

---

## Prompt Pembuka: Aturan Sesi

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi
- **Prompt Kelompok:**
  > "Kamu adalah asisten pemrograman untuk proyek kuliah kelompok kami.
  >
  > PROYEK
  > Mini-GPT (decoder-only Transformer) dari nol dengan PyTorch untuk memprediksi
  > karakter berikutnya pada teks Bahasa Indonesia (dataset: indonesian-nlp/wikipedia-id
  > dari Hugging Face). Saya Anggota 1 (Ketua, Prompt Engineer & Arsitektur Model).
  > Di sesi ini saya akan membuat src/config.py dan src/model.py secara bertahap.
  >
  > ATURAN KODE
  > - Tulis dari prinsip dasar. Jangan menyalin dari tutorial/repo terkenal (nanoGPT, minGPT, dll).
  > - Dilarang: nn.Transformer, nn.TransformerDecoder, nn.MultiheadAttention,
  >   F.scaled_dot_product_attention, model/tokenizer pretrained.
  > - Boleh: nn.Linear, nn.Embedding, nn.LayerNorm, nn.GELU, nn.Dropout, torch.tril, F.cross_entropy.
  > - Kerjakan HANYA bagian yang saya minta di setiap prompt. Jangan menulis bagian berikutnya duluan.
  > - Jelaskan dalam Bahasa Indonesia, termasuk alur shape tensor (B=batch, T=panjang konteks,
  >   C=n_embd, H=n_head, hs=C/H, V=vocab_size).
  > - Setiap jawaban berisi kode + penjelasan + cara mengujinya.
  >
  > ARSITEKTUR
  > idx (B,T) -> token embedding + position embedding -> x (B,T,C)
  > -> n_layer x Block [ x = x + MultiHeadAttention(LayerNorm(x)); x = x + FeedForward(LayerNorm(x)) ]
  > -> LayerNorm akhir -> Linear head (C->V) -> logits (B,T,V) -> cross-entropy
  > FeedForward: Linear(C,4C) -> GELU -> Linear(4C,C) -> Dropout
  >
  > HYPERPARAMETER AWAL
  > block_size=128, n_layer=4, n_head=4, n_embd=256, dropout=0.1,
  > batch_size=64, learning_rate=3e-4 (AdamW), max_iters=5000, eval_interval=250,
  > eval_iters=100, seed=42, num_articles=5000
  >
  > KONTRAK ANTAR FILE (wajib diikuti, dipakai anggota lain)
  > - config.py: @dataclass GPTConfig dan TrainConfig
  > - model.py: GPT(config)
  >     forward(idx, targets=None) -> (logits (B,T,V), loss atau None)
  >     generate(idx, max_new_tokens, temperature=1.0, top_k=None) -> (B, T+max_new_tokens)
  > - data.py (dibuat Anggota 2): get_batch(split) -> x, y berbentuk LongTensor (B,T)
  >
  > TUGAS LOG
  > Sepanjang sesi ini, ingat setiap prompt saya, ringkasan jawabanmu, dan error yang
  > saya laporkan. Di akhir sesi saya akan meminta kamu membuat file log. Jangan buat log
  > sebelum saya minta.
  >
  > Jika paham, jawab "siap" dan ringkas aturan di atas dalam 3 poin. Jangan menulis kode dulu."
- **Alasan Khusus:** Aturan proyek, arsitektur, hyperparameter, dan kontrak antar file diberikan sekali di awal supaya semua jawaban berikutnya konsisten dan tidak melanggar larangan (misalnya nn.MultiheadAttention). LLM diminta menjawab "siap" dan meringkas 3 poin untuk memastikan ia paham sebelum menulis kode. Instruksi log dimasukkan sejak awal agar dokumentasi tidak tertinggal.
- **Output Model:** Menjawab "Siap" dan meringkas aturan dalam 3 poin: (1) lingkup sesi (`config.py` dan `model.py`, bertahap, hanya bagian yang diminta, setiap jawaban berisi kode + penjelasan shape + cara uji); (2) batasan kode (larangan `nn.Transformer`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, pretrained; daftar fungsi yang boleh); (3) arsitektur pre-LN, hyperparameter awal, kontrak antar file, dan log baru dibuat saat diminta. Tidak ada kode.

### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Bagian A: `src/config.py` (GPTConfig & TrainConfig)

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi
- **Prompt Kelompok:**
  > "Bagian A: src/config.py.
  > Buat dua @dataclass: GPTConfig (vocab_size, block_size, n_layer, n_head, n_embd, dropout)
  > dan TrainConfig (batch_size, learning_rate, max_iters, eval_interval, eval_iters, seed,
  > device otomatis cuda jika tersedia, dataset_name, dataset_revision, num_articles)
  > dengan nilai awal sesuai hyperparameter. vocab_size belum diketahui sebelum tokenizer dibuat:
  > beri default dan jelaskan cara mengisinya nanti. Tambahkan pengecekan bahwa n_embd habis
  > dibagi n_head. Beri contoh cara membuat dan mencetak config."
- **Prompt lanjutan:**
  > "buat itu pada folder ini D:\vibe code\src"
- **Alasan Khusus:** Config dibuat lebih dulu karena dipakai semua file. vocab_size diberi default 0 karena baru diketahui setelah tokenizer dibuat. Validasi n_embd habis dibagi n_head diminta agar kesalahan konfigurasi langsung terdeteksi dengan pesan jelas
- **Output Model:**
  - `GPTConfig` dengan `vocab_size=0` sebagai penanda "belum diisi". Cara mengisinya nanti: `GPTConfig(vocab_size=tokenizer.vocab_size)` atau `dataclasses.replace(cfg, vocab_size=...)`.
  - Validasi di `__post_init__` memakai `ValueError` (bukan `assert`, yang nonaktif dengan `python -O`): `n_embd % n_head == 0`, nilai positif, dan `dropout` di rentang [0, 1). Ada properti `head_size = n_embd // n_head`.
  - `TrainConfig` dengan `device` dari `field(default_factory=_deteksi_device)` ("cuda" jika tersedia), serta `dataset_revision=None` (versi terbaru; isi commit hash agar reprodusibel).
  - Diuji dengan `python src/config.py`. Device terdeteksi `cpu`.
  - Untuk prompt lanjutan, sesi dipindah ke folder `D:\vibe code` (bukan `D:\vibe code\src`) agar file berada di `D:\vibe code\src\config.py`, bukan `src\src\config.py`.
```python
@dataclass
class GPTConfig:
    vocab_size: int = 0      # V, 0 = belum diisi
    block_size: int = 128    # T maksimum (panjang konteks)
    n_layer: int = 4         # jumlah Block Transformer
    n_head: int = 4          # H, jumlah head attention
    n_embd: int = 256        # C, dimensi embedding
    dropout: float = 0.1

    def __post_init__(self):
        ...
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) harus habis dibagi n_head ({self.n_head}) "
                f"agar setiap head mendapat ukuran hs = n_embd / n_head yang bulat"
            )

@dataclass
class TrainConfig:
    ...
    device: str = field(default_factory=_deteksi_device)
    dataset_name: str = "indonesian-nlp/wikipedia-id"
    dataset_revision: Optional[str] = None  # None = versi terbaru; isi commit hash agar reprodusibel
    num_articles: int = 5000
```


### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Bagian B: Konsep Causal Self-Attention

### 1. TAHAP INISIASI
- **Jenis Prompt:** Konsep
- **Prompt Kelompok:**
  > "Bagian B: sebelum menulis kode attention, jelaskan konsepnya dulu tanpa kode:
  > 1. Apa peran query, key, dan value?
  > 2. Kenapa skor attention dibagi akar dari head_size? Apa yang terjadi jika tidak?
  > 3. Bagaimana causal mask segitiga bawah mencegah model melihat token masa depan?
  >    Beri contoh matriks kecil dengan T=4.
  > 4. Kenapa memakai banyak head, bukan satu head besar?"
- **Alasan Khusus:** Konsep ditanyakan sebelum kode supaya kelompok paham alasan di balik rumus (bukan hanya menerima kode). Empat pertanyaan dipilih karena itu hal yang paling mungkin ditanyakan saat presentasi.
- **Output Model:**
  1. Query = "informasi yang dicari", key = "label yang dimiliki", value = "isi yang dikirim". Skor `q·k` menghasilkan (B,T,T), softmax menghasilkan bobot, lalu rata-rata tertimbang dari v menghasilkan (B,T,hs). Key dan value dipisah karena kriteria pencocokan berbeda dari isi yang dikirim.
  2. Var(q·k) ≈ hs, sehingga std ≈ 8 untuk hs=64. Softmax menjadi jenuh: [8,0,−8] menghasilkan [0.9997, 0.0003, 0.0000], sedangkan setelah dibagi 8 menjadi [0.665, 0.245, 0.090]. Tanpa pembagian, attention hampir one-hot dan gradien ≈ 0.
  3. Contoh T=4 ("m a k a"): mask `tril`, skor mentah, posisi masa depan diisi −∞, lalu softmax per baris (mis. baris 3 menjadi [0.212, 0.576, 0.212, 0]). Mask diperlukan karena training memprediksi semua posisi paralel dan target posisi i ada di input posisi i+1. −∞ diberikan sebelum softmax agar tiap baris tetap berjumlah 1. Mask dipotong `[:T,:T]`.
  4. Satu head hanya menghasilkan satu distribusi softmax per token, sedangkan H head bisa mempelajari pola relasi berbeda secara paralel dengan biaya parameter yang sama (3·C·C). Alur shape: (B,T,C) → (B,H,T,hs) → skor (B,H,T,T) → (B,T,C) → proyeksi `Linear(C,C)`. Head yang terlalu banyak membuat hs terlalu kecil.

  Tidak ada kode (prompt konsep).


### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Bagian C: Kelas `Head` (satu head causal self-attention)

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi + Pengujian
- **Prompt Kelompok:**
  > "Bagian C: di src/model.py buat kelas Head untuk satu head causal self-attention.
  > Input x (B,T,C), output (B,T,head_size). Pakai nn.Linear tanpa bias untuk key, query, value;
  > mask torch.tril yang didaftarkan sebagai buffer berukuran block_size; softmax; dropout.
  > Jelaskan perubahan shape di setiap baris. Beri test yang membuktikan bahwa mengubah token
  > di posisi t+1 tidak mengubah output di posisi t."
- **Alasan Khusus:** Dimulai dari satu head sebagai unit terkecil agar mudah diuji. Mask dijadikan buffer agar tidak ikut dilatih. Uji causal diminta karena kebocoran token masa depan adalah kesalahan paling berbahaya pada GPT dan sulit terlihat dari loss saja.
- **Output Model:**
  - Branch baru `model/config-dan-model` dibuat sesuai aturan branch di `ketentuan/aturan-proyek.md`.
  - `Head(n_embd, head_size, block_size, dropout)` menerima angka biasa, bukan config. Mask `tril` didaftarkan dengan `register_buffer`.
  - Tabel shape per baris: (B,T,C) → k,q,v (B,T,hs) → skor (B,T,T) → mask → softmax → dropout → out (B,T,hs).
  - File test `src/test_model.py` berisi 4 test: shape (T=128, 10, 1); mask adalah buffer, bukan parameter; mengganti token di posisi t+1 tidak mengubah output posisi ≤ t (dan output posisi t+1 memang berubah, agar test tidak kosong); mengganti semua token t+1..T−1.
  - Test sempat tidak bisa dijalankan karena PyTorch belum terpasang (lihat Error #1).
  - Setelah PyTorch terpasang, semua 4 test lulus. LLM juga membuktikan test causal benar-benar bekerja: jika mask diganti semua 1, test gagal dengan pesan "kebocoran: output posisi <= 0 berubah saat token 1 diubah".
```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape                                  # x: (B, T, C)

        k = self.key(x)                                    # (B, T, hs)
        q = self.query(x)                                  # (B, T, hs)
        v = self.value(x)                                  # (B, T, hs)

        skor = q @ k.transpose(-2, -1)                     # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        skor = skor / math.sqrt(self.head_size)            # (B, T, T)

        mask = self.tril[:T, :T]                           # (T, T), dipotong sesuai T saat ini
        skor = skor.masked_fill(mask == 0, float("-inf"))  # (B, T, T)

        bobot = F.softmax(skor, dim=-1)                    # (B, T, T), setiap baris berjumlah 1
        bobot = self.dropout(bobot)                        # (B, T, T)

        out = bobot @ v                                    # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out
```


### 2. TAHAP PENANGANAN EROR / DEBUGGING
#### Error #1
- **Pesan Eror dari Notebook:** (dari terminal saat LLM mengecek PyTorch sebelum menjalankan test, bukan dari notebook)
```
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'torch'
```
  Pengecekan di Python 3.14:
```
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import torch; print(torch.__version__)
    ^^^^^^^^^^^^
ModuleNotFoundError: No module named 'torch'
```
- **Prompt Perbaikan ke LLM:** (jawaban atas pertanyaan LLM "Pasang PyTorch versi CPU (~200 MB) agar test bisa saya jalankan?")
  > "Ya, pasang"
- **Akar Masalah:** PyTorch belum terpasang di Python 3.12 maupun 3.14 di laptop. Ini masalah lingkungan, bukan kode. Sintaks `model.py` dan `test_model.py` sudah lolos `py_compile`.
- **Analisis & Solusi Kelompok:** Memasang PyTorch versi CPU dengan `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` (terpasang `torch-2.15.0+cpu`). Setelah itu `python src/test_model.py` menghasilkan 4 test lulus. pelajaran: Error ini bukan kesalahan kode, melainkan masalah lingkungan: PyTorch belum terpasang di versi Python yang sedang dipakai. Kami belajar bahwa sebelum menyalahkan kode, perlu dicek dulu versi Python yang aktif, karena sebuah library bisa terpasang di satu versi tetapi tidak di versi lain. Kami juga belajar bahwa sintaks kode bisa diperiksa terlebih dahulu dengan py_compile, sehingga kesalahan kode dan kesalahan lingkungan dapat dibedakan. Karena laptop yang dipakai tidak memiliki GPU, PyTorch versi CPU sudah cukup dan ukurannya jauh lebih kecil.

---

## Bagian E: `FeedForward` dan `Block`

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi + Konsep
- **Prompt Kelompok:**
  > "Bagian E: buat kelas FeedForward (Linear C->4C, GELU, Linear 4C->C, Dropout) dan kelas
  > Block yang memakai pre-LayerNorm dan residual connection:
  > x = x + attn(ln1(x)); x = x + ffwd(ln2(x)).
  > Jelaskan fungsi residual connection dan LayerNorm untuk stabilitas training."
- **Alasan Khusus:** Disusun sesuai arsitektur pre-LN yang sudah ditetapkan. Penjelasan residual dan LayerNorm diminta karena keduanya menentukan kestabilan training dan perlu dipahami kelompok.
- **Output Model:**
  - Catatan: prompt ini dikirim sebelum Bagian D. `Block` membutuhkan `MultiHeadAttention` yang belum ada, dan sesuai aturan "kerjakan hanya bagian yang diminta", LLM tidak membuatnya.
  - `FeedForward(n_embd, dropout)` bekerja per posisi: (B,T,C) → (B,T,4C) → (B,T,C).
  - `Block(config)` dengan pre-LN dan dua residual. Shape tetap (B,T,C), sehingga blok bisa ditumpuk.
  - **Residual:** turunan `x + f(x)` adalah `1 + f'(x)`, sehingga gradien punya jalur langsung (mencegah vanishing gradient). Di awal training setiap blok kurang lebih meneruskan x apa adanya, dan informasi embedding terjaga.
  - **LayerNorm:** menormalkan per token (rata-rata 0, varians 1, lalu γ dan β) agar skala x tidak membesar. Pre-LN lebih stabil daripada Post-LN karena jalur residual tetap bersih. Tidak bergantung batch seperti BatchNorm. Pre-LN juga menjadi alasan LayerNorm akhir diperlukan di GPT.
  - Test baru: shape dan jumlah parameter FeedForward (525.568), serta sifat per posisi. Test Block (shape dan causal) dibuat untuk dilewati otomatis selama `MultiHeadAttention` belum ada.
  - Hasil: 6 lulus, 2 dilewati. Rangkaian Block dicek dengan pengganti sementara (satu `Head` selebar C) yang tidak disimpan ke repo, dan hasilnya shape dan causal OK.
```python
class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # (B, T, C)  -> (B, T, 4C)
            nn.GELU(),                       # (B, T, 4C), non-linear
            nn.Linear(4 * n_embd, n_embd),   # (B, T, 4C) -> (B, T, C)
            nn.Dropout(dropout),             # (B, T, C)
        )

class Block(nn.Module):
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
```


### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Bagian F: Kelas `GPT` (forward, loss, inisialisasi bobot, jumlah parameter)

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi + Pengujian
- **Prompt Kelompok:**
  > "Bagian F: buat kelas GPT(config) yang menggabungkan token embedding, position embedding,
  > n_layer Block, LayerNorm akhir, dan Linear head ke vocab_size.
  > forward(idx, targets=None) mengembalikan (logits, loss); loss dihitung dengan F.cross_entropy
  > jika targets diberikan. Tambahkan inisialisasi bobot sederhana dan fungsi untuk menghitung
  > jumlah parameter. Beri test dengan input torch.randint: cek shape logits (B,T,V) dan bahwa
  > loss awal mendekati ln(vocab_size). Jelaskan kenapa nilainya seharusnya begitu."
- **Prompt lanjutan:** prompt yang sama persis dikirim sekali lagi. LLM tidak menulis ulang kode, hanya merangkum bahwa Bagian F sudah selesai dan menanyakan apakah yang dimaksud adalah Bagian D.
- **Alasan Khusus:** Bagian perakit semua komponen. Loss awal ≈ ln(vocab_size) diminta sebagai sanity check bahwa inisialisasi dan loss benar sebelum training. Prompt terkirim dua kali, jadi jujur saja tulis bahwa pengiriman kedua tidak disengaja.
- **Output Model:**
  - `GPT(config)` menolak `vocab_size == 0` dengan `ValueError` dan menolak `T > block_size`.
  - Inisialisasi `_init_bobot`: `Linear` dan `Embedding` diisi N(0, 0.02), bias 0, LayerNorm dibiarkan default. Fungsi `jumlah_parameter()`.
  - Alur shape: idx (B,T) → tok (B,T,C) + pos (T,C) → blocks → ln_f → logits (B,T,V). Untuk loss, B·T diratakan menjadi N.
  - **Kenapa loss awal ≈ ln V:** logits awal ≈ 0, sehingga softmax rata dengan p = 1/V, dan loss = −ln(1/V) = ln V. Selisih kecil dijelaskan oleh std logits ≈ 0.02·√256 = 0.32, sehingga loss ≈ ln V + σ²/2 ≈ 4.655. Loss awal yang jauh di atas ln V berarti model "yakin tapi salah" (inisialisasi terlalu besar).
  - 5 test baru. Hasil: 7 lulus, 6 dilewati (masih menunggu `MultiHeadAttention`). Dengan pengganti sementara: loss awal 4.6547 vs ln(100) = 4.6052, dan semua test GPT lulus.
```python
        self.token_embedding = nn.Embedding(config.vocab_size, C)      # V -> C
        self.position_embedding = nn.Embedding(config.block_size, C)   # posisi 0..block_size-1 -> C
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(C)                                    # LayerNorm akhir (wajib di pre-LN)
        self.lm_head = nn.Linear(C, config.vocab_size)                 # C -> V
        self.apply(self._init_bobot)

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
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
```
  (Versi awal memakai `.view`; diganti `.reshape` setelah review kritis, lihat bagian Review.)

### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Bagian G: Method `generate`

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi + Konsep
- **Prompt Kelompok:**
  > "Bagian G: tambahkan method generate(idx, max_new_tokens, temperature=1.0, top_k=None)
  > ke kelas GPT. Potong konteks ke block_size terakhir, ambil logits posisi terakhir,
  > bagi dengan temperature, terapkan top_k jika ada, softmax, lalu sampling dengan
  > torch.multinomial. Gunakan torch.no_grad. Jelaskan efek temperature dan top_k.
  > Beri contoh pemanggilan dan cek panjang output."
- **Alasan Khusus:** Dipisah dari kelas utama karena hanya dipakai saat inferensi. Efek temperature dan top-k ditanyakan karena menentukan kualitas teks hasil akhir. Uji dibuat dengan panjang yang melewati block_size untuk membuktikan pemotongan konteks.
- **Output Model:**
  - `@torch.no_grad()` dipakai. `temperature <= 0` dan `top_k <= 0` ditolak.
  - Alur per langkah: `idx[:, -block_size:]` → logits (B,T',V) → posisi terakhir (B,V) / temperature → top-k (selain k teratas diisi −∞) → softmax → multinomial (B,1) → cat menjadi (B,T+1).
  - **Temperature:** T<1 membuat distribusi lebih tajam (aman tetapi cenderung mengulang), T>1 lebih datar (variatif tetapi lebih acak), T→0 mendekati greedy. Contoh logits [2,1,0]: T=1 → [0.67,0.24,0.09], T=0.5 → [0.87,0.12,0.02], T=2 → [0.51,0.31,0.19].
  - **top_k:** membuang "ekor panjang" berpeluang kecil. `top_k=1` sama dengan greedy. Titik awal yang disarankan: `temperature=0.8, top_k=20`.
  - 3 test baru: panjang output (1+20) dan (5+150) (melewati block_size), `top_k=1` sama dengan argmax, dan parameter salah ditolak. Hasil: 7 lulus, 9 dilewati. Dengan pengganti sementara semua lulus, dan input (2,1) menghasilkan output (2,51).
```python
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        ...
        for _ in range(max_new_tokens):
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
```


### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Bagian D: `MultiHeadAttention`

### 1. TAHAP INISIASI
- **Jenis Prompt:** Inisiasi
- **Prompt Kelompok:** (jawaban atas pertanyaan LLM "Kerjakan Bagian D (MultiHeadAttention) sekarang?")
  > "Ya, Bagian D"
- **Alasan Khusus:** Dikerjakan setelah G karena aturan "satu prompt satu bagian": Block sudah menunggu MHA, tapi LLM tidak membuatnya duluan. Urutannya berbeda dari rencana A sampai I, dan itu tidak apa-apa dicatat apa adanya.
- **Output Model:**
  - `MultiHeadAttention(n_embd, n_head, block_size, dropout)` terdiri dari `nn.ModuleList` berisi H buah `Head` (hs = C/H), lalu `torch.cat` di dim=-1 menjadi (B,T,C), lalu `proj = Linear(C,C)`, lalu dropout. `n_embd` yang tidak habis dibagi `n_head` ditolak.
  - `ModuleList` dipakai (bukan list Python) agar parameter terdaftar. `proj` mencampur hasil antar head. Causal tetap terjaga karena `cat` dan `proj` bekerja per posisi.
  - Parameter per MHA: 3C² + C² + C = 262.400.
  - Catatan efisiensi: H head dijalankan bergantian; versi Q/K/V sekaligus lebih cepat tetapi ditunda.
  - 3 test baru (shape dan parameter, penolakan pembagian tidak bulat, causal). Hasil: **19 lulus, 0 dilewati**. Loss awal 4.6438 vs ln(100) = 4.6052. Jumlah parameter model 3.240.548.
```python
class MultiHeadAttention(nn.Module):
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
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # H x (B, T, hs) -> (B, T, C)
        out = self.proj(out)                                 # (B, T, C)
        out = self.dropout(out)                              # (B, T, C)
        return out
```


### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## Review Kritis `src/model.py` (prompt tanpa label bagian)

### 1. TAHAP INISIASI
- **Jenis Prompt:** Review
- **Prompt Kelompok:**
  > "Tolong review secara kritis:
  > 1. Apakah ada kebocoran informasi dari token masa depan?
  > 2. Apakah ada yang melanggar aturan proyek (komponen terlarang)?
  > 3. Apakah ada bagian yang tidak efisien atau tidak konsisten dengan kontrak?
  > 4. Saran perbaikan beserta alasannya. Jangan tulis ulang seluruh file;
  >    tunjukkan hanya bagian yang perlu diubah."
- **Alasan Khusus:** LLM diminta menjadi reviewer kritis untuk menemukan masalah yang tidak terlihat dari uji biasa (kebocoran, komponen terlarang, efisiensi). Instruksi "jangan tulis ulang seluruh file" supaya perubahan kecil dan mudah dipahami kelompok.
- **Output Model:**
  1. **Kebocoran:** tidak ada. Diuji di level GPT penuh (T=32, semua t), hasilnya 0 posisi bocor. Mask diberikan sebelum softmax, dropout setelah softmax aman, dan komponen lain bekerja per token. Titik rawan yang tersisa ada di luar model: pergeseran `y` di `get_batch`.
  2. **Komponen terlarang:** tidak ada. Catatan: `F.softmax`, `torch.topk`, `torch.multinomial`, `nn.Sequential`, dan `nn.ModuleList` tidak tercantum di daftar "boleh" pada prompt pembuka; disarankan ditambahkan ke dokumen. Catatan orisinalitas: susunan Head → MHA → FFN → Block → GPT adalah pola umum di materi pengajaran, jadi pemahaman per baris perlu disiapkan untuk presentasi.
  3. **Temuan:** (1) bug `view` pada targets non-contiguous; (2) `generate` tidak mematikan dropout; (3) belum ada test causal di level GPT; (4) mask disalin 16 kali dan ikut tersimpan di checkpoint (~1 MB); (5) loop H head (opsional); (6) `Dilewati`/`hasattr` di test tidak berguna lagi; (7) type hint perlu `Optional`.
  4. Saran perbaikan per temuan beserta alasannya. Prioritas: 1, lalu 2–3, lalu 4; nomor 5–7 boleh ditunda.


### 2. TAHAP PENANGANAN EROR / DEBUGGING
#### Error #1
- **Pesan Eror dari Notebook:** (bukan dari notebook. Ditemukan LLM saat review dengan memanggil `model(x, y)` dengan `y = data[:, 1:]`. Skrip LLM hanya mencetak 90 karakter pertama pesannya.)
```
view GAGAL: view size is not compatible with input tensor's size and stride (at least one dimension sp
```
  Pesan utuh, direproduksi dengan operasi yang sama (`y.view(...)` pada `y = data[:, 1:]`):
```
Traceback (most recent call last):
  File "<string>", line 5, in <module>
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```
- **Prompt Perbaikan ke LLM:** (jawaban atas pertanyaan LLM "Terapkan perbaikan nomor 1–4?")
  > "Ya, terapkan 1–4"
- **Akar Masalah:** `.view()` hanya bisa dipakai pada tensor yang tersusun berurutan di memori (contiguous). `y = data[:, 1:]` (pola umum `get_batch`) tidak contiguous, sehingga perhitungan loss crash.
- **Analisis & Solusi Kelompok:** `logits.view(...)` dan `targets.view(...)` diganti `.reshape(...)`, yang menyalin data hanya jika perlu. Ditambah `test_gpt_targets_non_contiguous`. pelajaran: Error ini muncul karena .view() hanya dapat dipakai pada tensor yang tersusun berurutan di memori (contiguous), sedangkan target hasil slicing seperti data[:, 1:], yang merupakan pola umum pada get_batch, tidak memenuhi syarat itu. Kami belajar bahwa .reshape() lebih aman karena hanya menyalin data bila diperlukan. Bug ini ditemukan lewat review kritis dan bukan saat training, sehingga kami belajar bahwa memeriksa kode dengan pola data yang nyata dapat menangkap masalah sebelum proses training yang memakan waktu. Kami juga menyadari bahwa model bergantung pada bentuk tensor yang dihasilkan anggota lain, jadi kontrak antar file perlu diuji, bukan sekadar diasumsikan. Untuk mencegah kesalahan serupa, kami menambahkan uji test_gpt_targets_non_contiguous.

### 3. TAHAP OPTIMASI
- **Prompt Optimasi:**
  > "Ya, terapkan 1–4"
- **Perubahan:**
  1. `view` → `reshape` di loss.
  2. `generate` menyimpan mode awal, memanggil `self.eval()`, menjalankan loop sampling di method `_sampling`, lalu mengembalikan mode di blok `try/finally`.
  3. Test baru `test_gpt_causal_logits` (sanity check wajib §6) dan `test_gpt_targets_non_contiguous`, serta `test_generate_saat_mode_train`.
  4. Mask `tril` menjadi `torch.bool` dengan `persistent=False`, dipakai sebagai `masked_fill(~mask, -inf)`. `test_head_mask_buffer` disesuaikan.
```python
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)),
            persistent=False,
        )
        ...
        skor = skor.masked_fill(~mask, float("-inf"))      # (B, T, T)
        ...
            loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        ...
        mode_awal = self.training
        self.eval()
        try:
            idx = self._sampling(idx, max_new_tokens, temperature, top_k)
        finally:
            self.train(mode_awal)
        return idx
```
- **Metrik Sebelum → Sesudah:**
  - Jumlah test lulus: 19 → 22 (0 dilewati).
  - Loss dengan targets non-contiguous: `RuntimeError` → berhasil dihitung.
  - Greedy `generate` (`top_k=1`) dalam mode `train()` dengan seed berbeda: hasil berbeda → identik, dan mode train dikembalikan.
  - Kunci `tril` di `state_dict`: 16 (262.144 elemen, ~1,0 MB) → 0.
  - Loss awal tetap 4.6438 dan jumlah parameter tetap 3.240.548 (perilaku model tidak berubah).

---

## Bagian I: Uji Overfit 1 Batch

### 1. TAHAP INISIASI
- **Jenis Prompt:** Pengujian
- **Prompt Kelompok:**
  > "Bagian I: buat skrip uji singkat (boleh di bagian if __name__ == "__main__" pada model.py)
  > yang melatih GPT selama 300 iterasi pada SATU batch data acak (torch.randint) yang sama
  > dengan AdamW lr=1e-3, lalu mencetak loss setiap 50 iterasi. Loss seharusnya turun mendekati 0.
  > Jelaskan kenapa uji overfit 1 batch penting sebelum training sungguhan."
- **Alasan Khusus:** Memisahkan bug kode dari masalah data atau hyperparameter sebelum training sungguhan yang lama. Jika model tidak bisa menghafal satu batch kecil, pasti ada bug di kode.
- **Output Model:**
  - Skrip di blok `__main__` pada `model.py` (jalankan dengan `python src/model.py`). `config` di-import di dalam blok ini agar `import model` tidak bergantung pada `config.py`. Seed dan device diambil dari `TrainConfig`.
  - Batch dibentuk seperti `get_batch`: `data` (8, 129), `x = data[:, :-1]`, `y = data[:, 1:]`. `dropout=0.0` khusus untuk uji ini, karena yang diuji adalah kemampuan menghafal, bukan regularisasi.
  - Hasil (CPU, 74,3 detik): iter 0: 4.6438 | 50: 0.0112 | 100: 0.0036 | 150: 0.0025 | 200: 0.0018 | 250: 0.0014 | 300: 0.0011.
  - **Kenapa penting:** model 3,2 juta parameter pasti bisa menghafal 1.024 token jika kodenya benar. Jika loss tidak turun, penyebabnya bug (gradien tidak mengalir, parameter tidak terdaftar, lupa `zero_grad`, target salah pasangan), bukan hyperparameter. Uji ini memisahkan bug kode dari masalah data atau hyperparameter, murah dijalankan, dan sekaligus mengecek loss awal, `backward`, dan target non-contiguous. Uji ini tidak membuktikan kemampuan generalisasi.
  - Dengan uji ini, kelima sanity check di `arsitektur-model.md` §6 lulus.
```python
    cfg = GPTConfig(vocab_size=100, dropout=0.0)
    model = GPT(cfg).to(device)

    B, T = 8, cfg.block_size
    data = torch.randint(0, cfg.vocab_size, (B, T + 1), device=device)
    x, y = data[:, :-1], data[:, 1:]                                   # (B, T), (B, T)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for it in range(301):
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if it % 50 == 0:
            print(f"iter {it:3d} | loss {loss.item():.4f}")
```

### 2. TAHAP PENANGANAN EROR / DEBUGGING
Tidak ada error.

---

## RINGKASAN SESI
- **Hasil akhir:**
  - `src/config.py`: `GPTConfig` dan `TrainConfig` dengan validasi.
  - `src/model.py`: `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, dan `GPT` (forward + loss, inisialisasi bobot, `jumlah_parameter`, `generate` dengan temperature dan top-k), ditambah uji overfit 1 batch di `__main__`.
  - Model baseline: 3.240.548 parameter (vocab 100), sesuai kontrak di `ketentuan/arsitektur-model.md`.
- **Cara verifikasi:**
  - `python src/test_model.py`: 22 lulus, 0 dilewati. Mencakup shape, mask, causal di level Head/MHA/Block/GPT, loss awal 4.6438 ≈ ln(100) = 4.6052, targets non-contiguous, jumlah parameter, dan generate (panjang output, top_k=1 = argmax, mode train).
  - `python src/model.py`: loss overfit 1 batch turun dari 4.6438 ke 0.0011 dalam 300 iterasi.
  - `python src/config.py`: mencetak config default.
- **Tindak lanjut:**
  1. Saran review nomor 5–7 belum dikerjakan: Q/K/V semua head sekaligus (hanya jika training lambat), menghapus `Dilewati`/`hasattr` di test, dan type hint `Optional`.
  2. Tambahkan `F.softmax`, `torch.topk`, `torch.multinomial`, `nn.Sequential`, dan `nn.ModuleList` ke daftar "boleh" di dokumen ketentuan.
  3. Integrasi dengan `data.py` (Anggota 2): isi `vocab_size` dari tokenizer, pastikan `y` = `x` digeser 1 posisi. Lalu dengan `train.py` (Anggota 3).
  4. Commit di branch `model/config-dan-model` dengan baris `Log: logs/2026-11-25_02_config-dan-model.md`, lalu buat Pull Request ke `main`.
  5. Tambahkan baris log ini ke tabel `logs/README.md` dan simpan ekspor chat di `logs/`.

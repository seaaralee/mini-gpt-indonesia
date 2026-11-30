# Laporan Akhir: Mini-GPT Bahasa Indonesia

**Mata kuliah:** Generative AI · **Proyek:** Vibe Coding Generative AI from Scratch
**Repositori:** https://github.com/seaaralee/mini-gpt-indonesia

| No | Nama | NIM | Peran |
|---|---|---|---|
| 1 | Mutia Rani Zahra Meilani | 2311102182 | Ketua: Prompt Engineer & Arsitektur Model |
| 2 | Meutya Azzahra Efendi | 2311102166 | Data Pipeline & Preprocessing Engineer |
| 3 | Lailatur Rahmah | 2311102177 | Training Loop & Hyperparameter Tuning Engineer |
| 4 | Fatik Nurimamah | 2311102190 | Lead Documentarian & Error Handler |

---

## 1. Pendahuluan

Kelompok memilih topik **Mini-Transformer (GPT minimalis)** dari daftar pilihan di `ketentuan/ketentuan.pdf`: model *decoder-only Transformer* yang memprediksi token berikutnya memakai self-attention tanpa RNN. Token yang dipakai adalah **karakter**, dan data latihnya adalah artikel Wikipedia Bahasa Indonesia.

Tujuan proyek:
1. Membangun seluruh komponen inti model dari nol dengan PyTorch, tanpa `nn.Transformer`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, bobot pretrained, atau tokenizer pretrained.
2. Mengerjakan semuanya dengan *vibe coding* bersama LLM, dan mencatat setiap sesi di `logs/` mulai dari inisiasi, penanganan error, sampai optimasi.
3. Melatih, menyetel (tuning), dan melanjutkan training model, lalu mendokumentasikan metrik dan contoh teks yang dihasilkan.

## 2. Metodologi Vibe Coding

- **Aturan bersama** disusun di awal (`ketentuan/aturan-proyek.md`, `ketentuan/ketentuan-prompt.md`). Setiap chat dimulai dengan *Prompt Pembuka* yang sama, sehingga LLM berbeda di tiap anggota (Claude, Claude Code, GitHub Copilot/Codex) tetap mengikuti larangan dan arsitektur yang sama.
- **Satu prompt = satu modul kecil.** Contoh: ketika Codex langsung membuat seluruh `data.py` dalam satu respons, hasilnya dibatalkan dan modul dibangun ulang bertahap (`logs/2026-11-25_01_data.md`).
- **Kontrak antar-modul** (nama fungsi dan shape tensor) ditetapkan di `ketentuan/arsitektur-model.md` bagian 4, sehingga data (Anggota 2) dan model (Anggota 1) bisa dikerjakan paralel.
- **Variasi jenis prompt** yang tercatat di log: inisiasi, konsep (tanya jawab sebelum menulis kode), pengujian, review kritis, refactor, debugging, dan optimasi.
- **Git:** branch per tugas (`model/config-dan-model`, `data/data-pipeline`), commit dengan rujukan log, dan penggabungan lewat Pull Request (PR #1, PR #2).

| Sesi | Anggota | LLM | Isi |
|---|---|---|---|
| `2026-11-25_01_setup-aturan` | Mutia Rani | Claude Code | aturan, struktur repo, arsitektur, ketentuan prompt |
| `2026-11-25_02_config-dan-model` | Mutia Rani | Claude | `config.py`, attention, multi-head, FFN, block, GPT, generate, review, uji overfit |
| `2026-11-25_01_data` | Meutya | GitHub Copilot / Codex | `load_text`, `CharTokenizer`, split, `get_batch`, review, refactor, optimasi |
| `2026-11-27_03_train-finetune` | Lailatur | Claude Code | `train.py`, `finetune.py`, tuning, test |

## 3. Data Pipeline (`src/data.py`)

| Item | Nilai |
|---|---|
| Dataset | `indonesian-nlp/wikipedia-id`, revisi `518f9a8c7e17e058385fdb60a4f18977986759a3` (dikunci agar reprodusibel) |
| Pengambilan | `streaming=True`, 5.000 artikel pertama yang teksnya tidak kosong |
| Pembersihan | normalisasi akhir baris, spasi/tab berlebih dirapikan, baris kosong dibuang; huruf besar dan tanda baca dipertahankan |
| Tokenizer | `CharTokenizer` buatan sendiri, karakter dengan frekuensi < 5 menjadi `<unk>` (id 0) → **vocab 146** |
| Split | 90/10 **berurutan** (tidak diacak, mencegah kebocoran); tokenizer dibangun dari teks train saja |
| Ukuran | train 1.460.738 token, val 162.305 token (±1,6 MB teks); proporsi `<unk>` 0,0418% |
| Batch | `get_batch(split)` → `x, y` LongTensor `(B, T)`, `y = x` digeser 1 posisi; pengindeksan vektor dan generator acak terpisah untuk train dan val |

## 4. Arsitektur Model (`src/config.py`, `src/model.py`)

```
teks → CharTokenizer → idx (B, T)
     → Token Embedding (146 → 256) + Position Embedding (128 → 256)
     → 4 × Block:  x = x + MultiHeadAttention(LayerNorm(x))
                   x = x + FeedForward(LayerNorm(x))
     → LayerNorm → Linear (256 → 146) → logits (B, T, 146)
```

| Komponen | Detail |
|---|---|
| `Head` | Q, K, V tanpa bias; skor `Q·Kᵀ/√64`; mask segitiga bawah (`torch.tril`, buffer non-persistent); softmax; dropout |
| `MultiHeadAttention` | 4 head × 64 dimensi, digabung lalu `Linear(256, 256)` + dropout |
| `FeedForward` | `Linear(256, 1024) → GELU → Linear(1024, 256) → Dropout(0,1)` |
| `Block` | Pre-LayerNorm + residual di attention dan FFN |
| `GPT` | inisialisasi N(0, 0,02); loss cross-entropy; `generate` dengan temperature dan top-k (dropout dimatikan saat sampling) |
| Ukuran | `block_size` 128, `n_layer` 4, `n_head` 4, `n_embd` 256 → **3.264.146 parameter** |

**Uji kewarasan** (`src/test_model.py`, bagian dari 36 test): shape logits `(B, T, V)`, loss awal ≈ ln(V), causal mask (mengubah token masa depan tidak mengubah logits masa lalu, diuji di level head, block, dan GPT), targets non-contiguous, panjang output `generate`, dan uji overfit 1 batch (loss mendekati 0).

## 5. Training dan Tuning (`src/train.py`, `src/finetune.py`)

- **Loss kustom:** cross-entropy ditulis sendiri dengan log-softmax via `logsumexp` (stabil untuk logits besar) dan diuji sama dengan `F.cross_entropy`.
- **Loop:** per epoch, AdamW (weight decay 0,1), gradient clipping 1,0, evaluasi rata-rata 100 batch, perplexity = exp(val loss), checkpoint (bobot + config + vocab), CSV metrik per epoch, dan grafik loss.
- **Perangkat:** CPU (torch 2.15.0+cpu). Batch 32 memakan ±6 menit per epoch pada ft-002, dan 5,5 sampai 18 menit per epoch pada ft-003 (332,8 sampai 1.084,9 detik, tergantung beban CPU). Model final (24 epoch total, termasuk 5 epoch tuning) memakan **18.477 detik (±5,1 jam)**; fase lanjutan ft-003 saja 15.263 detik (±4,2 jam).
- **Early stopping:** `finetune.py --patience N` menghentikan training bila val loss tidak mengalahkan nilai terbaik selama N epoch berturut-turut. Checkpoint hanya disimpan saat val loss membaik, dan optimizer AdamW dibuat baru pada training lanjutan (hanya bobot yang dimuat dari checkpoint).

### 5.1 Baseline
`run-001` (lr 3e-4, batch 64, 5 epoch): val loss 2,377 → 1,648, **val PPL 5,19**.

### 5.2 Tuning learning rate × batch size (grid 3 × 3, 5 epoch)

| Batch \ lr | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|
| 32 | 6,55 | 4,73 | **4,66** |
| 64 | 7,68 | 5,19 | 4,91 |
| 128 | 9,25 | 6,14 | 5,84 |

*(nilai = val perplexity terbaik; sumber `outputs/tuning_5ep/tuning_results.csv`)*

![Perbandingan hyperparameter](perbandingan_hyperparameter_5ep.png)

Temuan:
- lr 1e-3 terbaik di semua batch size; lr 1e-4 terlalu lambat untuk 5 epoch.
- Batch 32 terbaik. Per epoch semua batch melihat jumlah token yang sama, sehingga batch 32 mendapat 356 update dibanding 89 untuk batch 128. Pada anggaran epoch yang sama, jumlah update lebih berpengaruh daripada ukuran batch.
- `tune5-bs64-lr0.0003` identik dengan `run-001`, yang menunjukkan hasil training reprodusibel (seed 42).

### 5.3 Training lanjutan (fine-tuning) dan model final
Checkpoint terbaik tuning (`tune-bs32-lr0.001`, epoch 5) dilanjutkan dengan `finetune.py` dua kali. Fine-tune memakai vocab dari checkpoint agar ID token tetap cocok dengan embedding. Sebelumnya, `ft-001` (1 epoch, lr 1e-4 dari `run-001`) dipakai sebagai uji integrasi `finetune.py`: val PPL 5,13 → 4,85.

- **`ft-002`:** lr 1e-3, batch 32, 10 epoch tanpa early stopping (total 15 epoch), val loss 1,3878, **val PPL 4,01**.
- **`ft-003` (model final):** dari checkpoint yang sama dengan lr 1e-3, batch 32, maksimal 20 epoch, **early stopping patience 3**. Epoch 6 sampai 15 identik dengan `ft-002` (hasil reprodusibel, seed 42). Val loss terbaik **1,3490 (PPL 3,85)** tercapai pada epoch lanjutan ke-16 (epoch total 21). Tiga epoch berikutnya tidak melampaui nilai itu (1,3631; 1,3725; 1,3515), sehingga training berhenti pada epoch lanjutan ke-19 (epoch total 24). Checkpoint terbaik: `outputs/checkpoints/ft-003_best.pt`; `best_ckpt.pt` masih berisi hasil `ft-002`.

![Train vs val loss model final (ft-003); sumbu epoch menghitung epoch dalam run lanjutan, epoch 1 = epoch total 6](ft-003_train_val_loss_300dpi.png)

*Grafik `ft-003_train_val_loss_300dpi.png`: garis putus-putus dan bintang merah menandai epoch terbaik (epoch lanjutan ke-16 = epoch total 21, val loss 1,3490). Setelah titik itu val loss naik, sedangkan train loss terus turun sampai epoch lanjutan ke-19, saat early stopping menghentikan training.*

## 6. Hasil

| Konfigurasi | Epoch total | Train loss | Val loss | Val PPL |
|---|---|---|---|---|
| Baseline `run-001` | 5 | 1,724 | 1,648 | 5,19 |
| Tuning terbaik | 5 | 1,568 | 1,539 | 4,66 |
| `ft-002` (tanpa early stopping) | 15 | 1,304 | 1,388 | 4,01 |
| **Final `ft-003` (`ft-003_best.pt`)** | **21** | **1,249** | **1,349** | **3,85** |

- Val perplexity turun **±26%** dari baseline (5,19 → 3,85).

**Metrik per epoch model final (`ft-003`, cuplikan; epoch 1 sampai 5 berasal dari tahap tuning):**

| Epoch total | Train loss | Val loss | Val PPL |
|---|---|---|---|
| 5 | 1,5684 | 1,5387 | 4,66 |
| 10 | 1,3733 | 1,4193 | 4,13 |
| 15 | 1,3038 | 1,3878 | 4,01 |
| 20 | 1,2514 | 1,3566 | 3,88 |
| **21** | 1,2490 | **1,3490** | **3,85** |
| 22 | 1,2417 | 1,3631 | 3,91 |
| 23 | 1,2340 | 1,3725 | 3,95 |
| 24 (berhenti) | 1,2259 | 1,3515 | 3,86 |

### 6.1 Analisis overfitting dan kualitas evaluasi
- **Awal overfitting.** Train loss terus turun sampai 1,2259 (epoch 24), sedangkan val loss berhenti membaik setelah epoch 21 dan naik di epoch 22 dan 23. Selisih train dan val loss yang diukur dengan dropout dimatikan (`analisis.py diagnosa`) membesar dari **0,06** pada checkpoint tuning terbaik (1,4643 vs 1,5257), menjadi **0,15** pada `ft-002` (1,2279 vs 1,3782), dan **0,19** pada `ft-003` (1,1655 vs 1,3520). Early stopping menghentikan training pada saat yang tepat, dan training lebih panjang pada data yang sama tidak lagi memberi perbaikan berarti.
- **Mengapa val loss tampak lebih rendah dari train loss di awal.** Dropout aktif saat training (menambah ±0,07 pada train loss yang dicatat) dan train loss dirata-ratakan sepanjang epoch. Mulai epoch 7 train loss sudah di bawah val loss, dan selisihnya terus melebar.
- **Noise evaluasi.** Val loss dihitung dari 100 batch acak sehingga noise-nya sekitar ±0,01. Selisih val loss epoch 21 (1,3490) dan epoch 24 (1,3515) hanya 0,0025, lebih kecil daripada noise itu, jadi epoch terbaik yang sebenarnya dapat bergeser sedikit.
- **Tidak ada data uji terpisah.** Data validasi dipakai untuk tuning, early stopping, dan memilih checkpoint terbaik, sehingga val loss terbaik cenderung sedikit optimistik. Tidak ada test set yang benar-benar tidak tersentuh.

**Contoh teks dari model final** (`src/generate.py --ckpt outputs/checkpoints/ft-003_best.pt`, temperature 0,8, top-k 10, 200 token baru, seed 42; hasil terpotong di akhir karena batas token; disimpan di `outputs/samples/ft-003_generate.txt`):

> **jakarta merupakan** bagian dari ordo Araneae. Asteroid ini juga merupakan bagian dari genus Corelius dan famili Araneidae. Spesies ini juga merupakan bagian dari genus Cerambycidae. Genus ini juga merupakan bagian dari

> **pohon jati berasal** dari Perancis, dan Paling Danau dan menjadi seorang di kota tujuh pada 10 Agustus 2015, dan berada di Kelas Xnowards, pada 15 Agustus 1994, kemudian merupakan produksi kelas melalui banyak kembali da

> **ayam termasuk hewan** menjadi masuk masing-masing dalam bumi. Mereka komplek kepada pertama kali mengacu macam setelah sejumlah seluruh acara kapal saat pendiri di Indonesia dan Portugal. Berkembang pada bulan Agustus 201

**Analisis luaran:**
- Ejaan kata, imbuhan, tanda baca, dan struktur kalimat Bahasa Indonesia sudah benar. Format tanggal dan nama tempat juga muncul.
- Model meniru gaya Wikipedia, terutama template artikel spesies ("ordo …, genus …, famili …"), karena artikel jenis ini banyak muncul di 5.000 artikel pertama dataset. Itu sebabnya prompt "jakarta merupakan" berlanjut ke taksonomi hewan.
- Isi kalimat sering tidak nyambung dengan prompt. Perplexity yang membaik (5,19 → 3,85) tidak otomatis memperbaiki makna: model baru menangkap pola bahasa, belum fakta. Ini wajar untuk model karakter 3,3 juta parameter dengan konteks 128 karakter, dan sesuai target di `ketentuan/arsitektur-model.md` bagian 7.

## 7. Penanganan Error

Semua error di bawah ini tercatat di log masing-masing sesi.

| # | Error | Modul / anggota | Akar masalah | Solusi |
|---|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'torch'` | model, Anggota 1 | PyTorch belum terpasang di versi Python yang aktif | pasang `torch` versi CPU; sintaks dicek dulu dengan `py_compile` untuk membedakan error kode dan lingkungan |
| 2 | `RuntimeError: view size is not compatible with input tensor's size and stride` | `GPT.forward`, Anggota 1 (ditemukan saat review) | `.view()` dipanggil pada targets hasil slicing (`data[:, 1:]`) yang tidak contiguous | ganti `.reshape()`, tambah `test_gpt_targets_non_contiguous` |
| 3 | `generate` masih memakai dropout | `GPT.generate`, Anggota 1 (review) | mode train tidak dimatikan saat sampling | `generate` memanggil `eval()` lalu mengembalikan mode awal |
| 4 | Round-trip tokenizer gagal pada teks uji | `CharTokenizer`, Anggota 2 | karakter di teks dummy muncul < `min_freq=5` sehingga menjadi `<unk>` | teks uji diulang 20 kali |
| 5 | Tes `prepare_data`/`get_batch` dummy gagal | `data.py`, Anggota 2 | 7 karakter `Z` jatuh di bagian train, bukan val | teks dummy diperbaiki agar `Z` dimulai setelah batas 90/10 |
| 6 | `EINVAL` saat Codex menjalankan pytest | alat LLM, Anggota 2 | masalah alat terminal Codex, bukan kode | pytest dijalankan manual di terminal VS Code (5 passed) |
| 7 | `No module named pytest` / `torch` / `matplotlib` | train, Anggota 3 | dependensi belum terpasang di Python 3.11 | `pip install torch pytest datasets matplotlib` |
| 8 | Peringatan HF Hub (tanpa `HF_TOKEN`, symlink Windows) | data, Anggota 2 & 3 | peringatan lingkungan, bukan error program | diabaikan; cache dataset tetap berfungsi |
| 9 | Waktu training lama dan bervariasi (332,8 sampai 1.084,9 detik per epoch pada `ft-003`) | train, Anggota 3 | training di CPU laptop tanpa GPU dengan beban CPU yang berubah-ubah | metrik dicatat per epoch ke CSV, dan early stopping menghentikan epoch yang tidak lagi memperbaiki val loss |

Selama training final, tuning, `generate.py`, dan pengujian, tidak ada traceback dari kode proyek. Hasil verifikasi terakhir: `python -m pytest src -q` → **36 passed**.

## 8. Kerja Sama Tim

- **Anggota 1** menyiapkan repo, aturan, dan arsitektur (`2f6c624`), membangun `config.py` dan `model.py` di branch `model/config-dan-model` (`a6f6412`), lalu menggabungkannya lewat PR #1.
- **Anggota 2** membangun `data.py` dalam 6 commit bertahap di branch `data/data-pipeline` (`be01710` … `0d0fa58`), digabung lewat PR #2.
- **Anggota 3** menambahkan `train.py`, `finetune.py`, `generate.py`, `analisis.py`, hasil run, dan notebook (`6efd42a`), lalu menjalankan training lanjutan `ft-002` dan `ft-003` (dengan early stopping) beserta rekap `hyperparameter_comparison.csv`.
- **Anggota 4** merapikan identitas anggota dan isi log (4 commit pada 29/11), dan bertanggung jawab atas kompilasi error, laporan akhir, dan bahan presentasi.
- Integrasi dijaga oleh kontrak di `arsitektur-model.md`. Contohnya, bug `view` (error #2) ditemukan karena model diuji dengan pola tensor yang dihasilkan `get_batch` milik Anggota 2.

## 9. Keterbatasan dan Pengembangan

1. **Data:** subset 5.000 artikel pertama (bukan sampel acak) didominasi artikel spesies, sehingga hasil generate bias. Ke depan, ambil artikel secara acak atau tambah jumlah artikel. Data juga kecil (±1,6 juta karakter): setelah epoch 21 val loss berhenti membaik sementara train loss terus turun (selisih 0,06 → 0,15 → 0,19), jadi hambatannya adalah data dan kapasitas model, bukan sekadar kurang lama dilatih.
2. **Model dan tokenizer:** model kecil (3,26 juta parameter) dengan tokenisasi karakter dan konteks 128 karakter harus belajar mengeja lebih dulu dan sulit mempertahankan topik. Tokenizer subword (BPE) buatan sendiri akan membuat konteks 128 token mencakup lebih banyak kata.
3. **Komputasi:** training di CPU (model final 24 epoch ≈ 5,1 jam) membatasi skala, yaitu ukuran model, jumlah data, dan lama training. CPU tidak langsung menyebabkan teks kurang koheren, tetapi menghalangi kelompok memperbesar model dan data. Dengan GPU, model bisa diperbesar (`n_layer`, `n_embd`, `block_size`).
4. **Eksperimen:** tuning baru mencakup lr dan batch size (5 epoch per kombinasi, sehingga cenderung menguntungkan batch kecil yang melakukan lebih banyak update). Dropout, weight decay, dan ukuran model belum diuji. Setelan sampling (temperature 0,8 dan top-k 10) hanya memakai nilai bawaan.
5. **Evaluasi:** tidak ada data uji terpisah, val loss memiliki noise sekitar ±0,01, dan tidak ada penilaian oleh manusia maupun metrik kualitas teks selain loss dan perplexity.
6. **Dokumentasi:** ekspor chat untuk 3 dari 4 sesi log belum dilampirkan (lihat `logs/README.md`), dan log sesi training lanjutan (`ft-002`, `ft-003`) belum tercatat.

## 10. Kesimpulan

Mini-GPT Bahasa Indonesia berhasil dibangun dari nol, mulai dari tokenizer, causal multi-head attention, training loop dengan loss kustom, tuning, training lanjutan dengan early stopping, sampai generate. Setiap tahap teruji (36 unit test) dan didokumentasikan di log. Tuning lr × batch size dan training lanjutan menurunkan perplexity validasi dari 5,19 ke **3,85** (±26%) pada epoch total 21, ketika training berhenti otomatis di epoch 24. Model menghasilkan teks dengan ejaan dan gaya Bahasa Indonesia yang benar, walaupun maknanya belum koheren. Selisih train dan val loss yang melebar (0,06 → 0,15 → 0,19) menunjukkan awal overfitting, dan evaluasi masih terbatas karena tidak ada data uji terpisah.

## Lampiran

| Bukti | Lokasi |
|---|---|
| Log interaksi LLM | `logs/` (indeks: `logs/README.md`) |
| Catatan semua run | `outputs/EKSPERIMEN.md` |
| Metrik per epoch | `outputs/runs/*.csv` (termasuk `ft-003_metrics.csv` dan `final_ft-003_metrics.csv`), `outputs/tuning_5ep/*.csv` |
| Rekap semua run | `hyperparameter_comparison.csv` |
| Grafik | `outputs/ft-003_train_val_loss_300dpi.png`, `outputs/ft-003_loss.png`, `outputs/final_train_vs_val_loss.png`, `outputs/perbandingan_hyperparameter_5ep.png`, `outputs/run-001_loss.png`, `outputs/ft-001_loss.png`, `outputs/ft-002_loss.png` |
| Contoh generate | `outputs/samples/` (termasuk `ft-003_generate.txt`) |
| Notebook ringkasan | `notebooks/hasil_akhir.ipynb` |

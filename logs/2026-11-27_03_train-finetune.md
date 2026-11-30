# LOG INTERAKSI LLM - KELOMPOK [Nama Kelompok]

- **Tanggal Sesi:** 27/11/2026
- **Anggota & Peran:** [Nama] — Anggota 3 (Training Loop & Hyperparameter Tuning)
- **Cakupan Sesi:** `train.py` (custom Cross Entropy, training loop berbasis epoch, AdamW, gradient clipping, validasi, perplexity, checkpoint, CSV, grafik, tuning lr × batch size), `finetune.py` (fine-tuning dari checkpoint dengan vocab checkpoint), `test_train.py`
- **LLM yang Dipakai:** Claude (Claude Code, model Haiku 5.5)
- **Tautan Sesi Chat:** [isi: share link, atau nama file ekspor chat di `logs/`, mis. `2026-11-27_03_train-finetune_chat.md`]
- **Branch / Commit:** [isi: `train/...` / hash commit]
- **File yang Dibuat/Diubah:** `src/train.py`, `src/finetune.py`, `src/test_train.py` (baru); `outputs/EKSPERIMEN.md` (diisi); `outputs/runs/` dan `outputs/checkpoints/` (keluaran run)

---

## KRONOLOGI PROMPT & RESPONS

### Bagian A: train.py & finetune.py

### 1. TAHAP INISIASI (Meminta Kode Awal)

- **Jenis Prompt:** Inisiasi (dengan pemeriksaan isi folder dan aturan proyek lebih dulu)
- **Prompt Kelompok:**
  > "Saya adalah Anggota 3 (Training Loop & Hyperparameter Tuning Engineer) dalam proyek Mini-GPT menggunakan PyTorch.
  >
  > Periksa seluruh isi folder project saat ini, lalu langsung implementasikan tugas saya dengan membuat dan mengisi file train.py dan finetune.py.
  >
  > Implementasikan custom Cross Entropy Loss, training loop berbasis epoch, AdamW, gradient clipping, validation, fine-tuning, hyperparameter tuning (learning rate dan batch size), pencatatan loss dan perplexity, checkpoint, CSV, serta grafik evaluasi.
  >
  > Integrasikan dengan config.py, data.py, dan model.py yang sudah ada. Jangan mengubah file anggota lain atau arsitektur model.
  >
  > Jalankan pengujian, perbaiki error jika ditemukan, dan simpan seluruh hasil ke folder project. Berikan penjelasan setiap implementasi dalam Bahasa Indonesia. Jangan membuat data atau hasil eksperimen palsu."
- **Alasan Khusus:** Prompt meminta modul besar sekaligus. Dipecah dalam sesi ini menjadi fungsi-fungsi kecil (CE, evaluasi, checkpoint/CSV/grafik, loop, tuning) sesuai `arsitektur-model.md` bagian 4 dan 5. Kontrak `train.py` (ckpt di `outputs/checkpoints/ckpt.pt`, grafik `outputs/run-XXX_loss.png`) diikuti langsung. Cross entropy ditulis sendiri karena `model.py` menghitung loss dengan `F.cross_entropy`; loss dihitung ulang di `train.py` dari logits.
- **Output Model:** Membaca `ketentuan/aturan-proyek.md`, `arsitektur-model.md`, `ketentuan-prompt.md`, `outputs/EKSPERIMEN.md`, serta `config.py`, `data.py`, `model.py`, dan test yang ada. Menghasilkan:
  - `src/train.py`: `cross_entropy_kustom`, `estimate_loss`, `simpan_checkpoint`/`muat_checkpoint`, `tulis_csv_baris`, `simpan_grafik`, `latih` (loop per epoch), `siapkan_data`, `tuning`, dan CLI `argparse`.
  - `src/finetune.py`: muat checkpoint, encode data baru dengan vocab checkpoint, baseline val loss sebelum fine-tune, lalu `latih`.
  - `src/test_train.py`: 9 test.

```python
def cross_entropy_kustom(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_p = logits - torch.logsumexp(logits, dim=-1, keepdim=True)   # (B, T, V)
    nll = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)       # (B, T)
    return nll.mean()
```

- **Keputusan Kelompok:** [isi: diterima apa adanya / dimodifikasi (apa & kenapa) / ditolak (kenapa)]

### 2. TAHAP PENANGANAN EROR / DEBUGGING

#### Error #1 (lingkungan, bukan kode proyek)

- **Pesan Eror dari Notebook:**

```
python : C:\Users\Lailatur Rahmah\AppData\Local\Programs\Python\Python311\python.exe: No module named pytest
```

- **Prompt Perbaikan ke LLM:** Tidak ada prompt; langsung dipasang dengan `python -m pip install torch pytest datasets`.
- **Akar Masalah (menurut analisis kelompok):** Dependensi belum terpasang di Python 3.11. Setelah `pytest` terpasang, muncul `ModuleNotFoundError: No module named 'torch'`, lalu `matplotlib` juga belum ada saat hendak membuat grafik.
- **Analisis & Solusi Kelompok:** Pasang `torch` (CPU, 2.15.0+cpu), `pytest`, `datasets`, dan `matplotlib`. Setelah itu `pytest` berjalan.

#### Error #2 (uji smoke pertama)

- **Pesan Eror dari Notebook:** Tidak ada traceback error pada `train.py`/`finetune.py` saat dijalankan. Hanya peringatan dari Hugging Face Hub:

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
UserWarning: `huggingface_hub` cache-system uses symlinks by default ... (Windows tanpa Developer Mode)
```

- **Prompt Perbaikan ke LLM:** Tidak diperlukan perbaikan kode.
- **Akar Masalah (menurut analisis kelompok):** Peringatan lingkungan (tanpa token HF, symlink Windows). Bukan error program.
- **Analisis & Solusi Kelompok:** Diabaikan; cache dataset tetap berfungsi. Teks korpus di-cache ke `data/cache/` (folder `data/` sudah di `.gitignore`).

### 3. TAHAP OPTIMASI (jika ada)

- **Prompt Optimasi:** "Periksa status proses hyperparameter tuning yang sedang berjalan. Pastikan eksperimen 9 kombinasi learning rate dan batch size benar-benar dieksekusi. Jika proses sebelumnya gagal karena folder outputs/tuning belum ada, buat folder tersebut dan jalankan ulang eksperimen yang gagal. Jangan mengulang eksperimen yang sudah berhasil. Pastikan semua hasil tersimpan dan tampilkan ringkasan setiap eksperimen."
- **Tahap Tuning:** Proses pertama berjalan dengan grid 2 × 3 (batch 32, 64) dan selesai. Grid diubah menjadi 3 × 3 (batch 32, 64, 128) dengan logika skip untuk kombinasi yang sudah punya catatan CSV lengkap. Enam kombinasi lama tidak diulang; tiga kombinasi batch 128 dijalankan. Hasil: 9 kombinasi, 2 epoch per kombinasi. Terbaik: lr 1e-3, batch 32, val PPL 6.45 (`outputs/tuning/tuning_results.csv`).
- **Tahap Tuning 5 epoch:** Grid 3 × 3 dijalankan ulang dengan 5 epoch per kombinasi di folder terpisah `outputs/tuning_5ep/` (tidak menimpa hasil 2 epoch). Semua 9 kombinasi selesai 5/5 epoch, tanpa error (EXIT 0). Terbaik: lr 1e-3, batch 32, val PPL 4.66 (val loss 1.5387). Ringkasan: `outputs/tuning_5ep/tuning_results.csv`; log: `outputs/tuning_5ep/tuning_stdout.log`. Tabel lengkap di `outputs/EKSPERIMEN.md`.
  - batch 32: lr 1e-4 → PPL 6.55; lr 3e-4 → PPL 4.73; lr 1e-3 → PPL 4.66
  - batch 64: lr 1e-4 → PPL 7.68; lr 3e-4 → PPL 5.19; lr 1e-3 → PPL 4.91
  - batch 128: lr 1e-4 → PPL 9.25; lr 3e-4 → PPL 6.14; lr 1e-3 → PPL 5.84
  - Batch 32 menang di kedua tuning (2 dan 5 epoch). Catatan: batch 128 hanya 89 update per epoch dibanding 356 untuk batch 32, jadi perbandingan ini menguntungkan batch kecil.
- **Generate contoh:** Dibuat dari checkpoint baseline (`run-001`), temperature 0.8, top-k 10, 200 token. Hasil ada di `outputs/EKSPERIMEN.md`.
- **Perubahan:** Baseline `run-001` memakai lr 3e-4, batch 64, 5 epoch. Fine-tune `ft-001` memakai lr 1e-4, 1 epoch.
- **Metrik Sebelum → Sesudah:**
  - `run-001` (baseline, 5 epoch): val loss 2.3772 (epoch 1) → 1.6475 (epoch 5); val PPL 10.77 → 5.19.
  - `ft-001` (fine-tune 1 epoch dari run-001): val PPL 5.13 (sebelum) → 4.85 (sesudah); val loss 1.6348 → 1.5780. Korpus sama, jadi ini uji integrasi, bukan domain baru.
- **Run terkait di `outputs/EKSPERIMEN.md`:** run-001, ft-001

---

## RINGKASAN SESI

- **Hasil akhir:** `train.py` dan `finetune.py` berjalan end-to-end pada data real (5000 artikel, revisi `518f9a8c7e17e058385fdb60a4f18977986759a3`). Checkpoint, CSV per epoch, grafik, dan catatan `EKSPERIMEN.md` tersimpan.
- **Cara verifikasi:**
  - `python -m pytest src/ -v` → 36 passed (27 test lama + 9 test baru).
  - `python src/train.py --epochs 5` → run-001, val PPL 5.19.
  - `python src/finetune.py --epochs 1 --lr 1e-4` → ft-001, val PPL 4.85; proporsi `<unk>` 0.0418% (vocab checkpoint dipakai).
- **Pelajaran / konsep yang dipahami:** Cross entropy stabil dengan log-softmax via `logsumexp`; perplexity = exp(loss); gradient clipping membatasi norm gradien; checkpoint menyimpan config + vocab agar generate/fine-tune konsisten; fine-tune harus memakai vocab yang sama dengan checkpoint.
- **Tindak lanjut:** Tuning 2 dan 5 epoch sudah selesai. Langkah berikutnya: fine-tune dengan domain teks baru, dan generate dari checkpoint terbaik (lr 1e-3, batch 32) jika ingin dibandingkan dengan baseline. `src/generate.py` sudah dibuat dan dijalankan (hasil sama dengan contoh di `EKSPERIMEN.md`, disimpan di `outputs/samples/generate_run-001.txt`). Ekspor chat asli dan isi kolom tautan di log ini.

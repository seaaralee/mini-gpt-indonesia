# LOG INTERAKSI LLM - KELOMPOK [Nama Kelompok]

- **Tanggal Sesi:** DD/MM/YYYY
- **Anggota & Peran:** [Nama] — [Peran]
- **Cakupan Sesi:** [semua modul yang dibahas, contoh: `config.py`, Head, Multi-Head Attention, Block, GPT, generate]
- **LLM yang Dipakai:** [contoh: ChatGPT / Claude / Gemini / Copilot]
- **Tautan Sesi Chat:** [share link AI, atau file ekspor chat di `logs/`]
- **Branch / Commit:** [contoh: `model/multihead-attention` / `a1b2c3d`]
- **File yang Dibuat/Diubah:** [contoh: `src/model/attention.py`]

---

## KRONOLOGI PROMPT & RESPONS

> Sesi dengan **satu modul**: langsung isi Tahap 1–3 di bawah.
> Sesi dengan **beberapa modul**: salin Tahap 1–3 untuk setiap modul dan beri judul `## Bagian A: <modul>`, `## Bagian B: <modul>`, dan seterusnya, sesuai urutan pengerjaan.

### 1. TAHAP INISIASI (Meminta Kode Awal)

- **Jenis Prompt:** [Inisiasi / Konsep / Pengujian / Review / Refactor / Debugging / Optimasi / Perbandingan]
- **Prompt Kelompok:**
  > "[Tulis prompt spesifik Anda di sini, verbatim]"
- **Alasan Khusus:** [Mengapa memakai pendekatan/instruksi ini?]
- **Output Model:** [Ringkasan skrip yang dihasilkan dan/atau cuplikan kode krusial]

```python
# cuplikan kode krusial (maks. ±30 baris)
```

- **Keputusan Kelompok:** [Diterima apa adanya / dimodifikasi (apa & kenapa) / ditolak (kenapa)]

### 2. TAHAP PENANGANAN EROR / DEBUGGING

> Ulangi blok ini untuk setiap error. Hapus bagian ini jika tidak ada error.

#### Error #1

- **Pesan Eror dari Notebook:**

```
[Salin traceback/pesan eror konsol secara UTUH]
```

- **Prompt Perbaikan ke LLM:**
  > "[Bagaimana Anda menanyakan solusi eror ke AI]"
- **Akar Masalah (menurut analisis kelompok):** [contoh: dimensi `head_size` tidak membagi habis `n_embd`]
- **Analisis & Solusi Kelompok:** [Bagaimana AI membantu memperbaiki eror dan pelajaran apa yang diambil]

### 3. TAHAP OPTIMASI (jika ada)

- **Prompt Optimasi:**
  > "[prompt]"
- **Perubahan:** [contoh: lr 3e-4 → 1e-3, tambah dropout 0.1]
- **Metrik Sebelum → Sesudah:** [contoh: val loss 2.85 → 2.41; perplexity 17.3 → 11.1]
- **Run terkait di `outputs/EKSPERIMEN.md`:** [ID run]

---

## RINGKASAN SESI

- **Hasil akhir:** [apa yang sekarang sudah berfungsi]
- **Cara verifikasi:** [perintah/test yang dijalankan dan hasilnya]
- **Pelajaran / konsep yang dipahami:** [poin yang siap dijelaskan saat presentasi]
- **Tindak lanjut:** [tugas berikutnya]

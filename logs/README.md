# Indeks Log Interaksi LLM

**Cara menambah log:**
1. Salin `TEMPLATE_LOG.md` menjadi `YYYY-MM-DD_NN_<topik>.md` (NN = nomor urut sesi hari itu). Jumlah sesi bebas: satu sesi boleh membahas satu atau beberapa modul, dan semuanya ditulis di kolom Modul.
2. Isi semua bagian, lalu tambahkan satu baris di tabel di bawah.
3. Ekspor chat dari LLM masing-masing (tombol **Share** untuk share link, atau Print → Save as PDF / salin ke Markdown) dan simpan di folder ini dengan nama yang sama ditambah `_chat`, mis. `2026-11-25_01_setup-aturan_chat.md`. Hapus token/password yang ikut tertempel sebelum commit.

| No | Tanggal | Log | Modul | Anggota | Tahap | Chat |
|---|---|---|---|---|---|---|
| 1 | 25/11/2026 | [2026-11-25_01_setup-aturan](2026-11-25_01_setup-aturan.md) | Setup aturan & struktur repo | [Nama] | inisiasi | [isi] |
| 2 | 25/11/2026 | [2026-11-25_02_config-dan-model](2026-11-25_02_config-dan-model.md) | `config.py`, Head, Multi-Head, FeedForward, Block, GPT, generate, review, uji overfit | [Nama] (Anggota 1) | inisiasi, pengujian, review | [isi] |
| 3 | 27/11/2026 | [2026-11-27_03_train-finetune](2026-11-27_03_train-finetune.md) | `train.py`, `finetune.py`, `test_train.py`: custom CE, loop epoch, AdamW, clipping, validasi, checkpoint, CSV, grafik, tuning, fine-tune | [Nama] (Anggota 3) | inisiasi, debugging, pengujian, optimasi | [isi] |

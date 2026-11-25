# Aturan Proyek

Ringkasan aturan dari `ketentuan.pdf` dan kesepakatan kelompok.

## 1. Larangan

- ❌ Copy-paste kode dari GitHub, blog, atau tutorial. Dokumentasi resmi PyTorch hanya untuk referensi fungsi dasar.
- ❌ Komponen siap pakai untuk inti model (daftar lengkap di `arsitektur-model.md`).
- ❌ Menulis log belakangan dengan cara mengarang. Log harus sesuai chat aslinya.
- ❌ Commit dataset, checkpoint (`.pt`), file > 50 MB, token Hugging Face/API key.

## 2. Kewajiban Log

Setiap kali memakai LLM untuk **membuat kode, memperbaiki error, atau tuning**:

> **Jumlah sesi bebas.** Satu sesi (satu chat LLM) boleh membahas satu modul saja atau beberapa modul sekaligus. Satu sesi = satu file log. Jika sesi membahas beberapa modul, tulis semuanya di **Cakupan Sesi** dan buat bagian terpisah untuk setiap modul di dalam log.

1. Salin `logs/TEMPLATE_LOG.md` menjadi `logs/YYYY-MM-DD_NN_<modul>.md`.
2. Isi prompt (apa adanya), alasan, output, error (utuh), dan solusinya.
3. Simpan share link atau ekspor chat (Markdown/PDF) di `logs/`, dan tulis nama LLM yang dipakai.
4. Tambahkan satu baris di tabel `logs/README.md`.

## 3. Aturan GitHub

- Setiap anggota commit dari **akun sendiri** (kerja sama tim dinilai dari riwayat commit).
- Jangan push langsung ke `main`. Buat branch per tugas: `model/...`, `data/...`, `train/...`, `docs/...`.
- Format commit:
  ```
  <tipe>: <ringkasan>

  Log: logs/YYYY-MM-DD_NN_<modul>.md
  ```
  `feat` = fitur baru · `fix` = perbaikan bug · `exp` = eksperimen · `docs` = dokumentasi/log
- Gabung ke `main` lewat **Pull Request**, di-review minimal 1 anggota lain.
- `git pull` dulu sebelum mulai kerja.

## 4. Rubrik → Bukti yang Disiapkan

| Kriteria | Bobot | Bukti |
|---|---|---|
| Kualitas & orisinalitas vibe coding | 30% | Kode modular di `src/` + variasi prompt di `logs/` |
| Log interaksi & dokumentasi LLM | 25% | `logs/` (inisiasi → error → optimasi) + ekspor chat |
| Fungsionalitas model & pelatihan | 25% | Grafik loss, `outputs/EKSPERIMEN.md`, contoh teks hasil generate |
| Kerja sama tim & integrasi | 20% | Riwayat commit & Pull Request semua anggota |

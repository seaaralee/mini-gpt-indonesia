# LOG INTERAKSI LLM - KELOMPOK [Nama Kelompok]

- **Tanggal Sesi:** 25/11/2026
- **Anggota & Peran:** [Nama] — [Peran]
- **Target Modul:** Setup aturan vibe coding, struktur repo, sistem dokumentasi & log
- **LLM yang Dipakai:** Claude Code (Claude Sonnet 5.5)
- **Tautan Sesi Chat:** [isi setelah ekspor, mis. `logs/2026-11-25_01_setup-aturan_chat.md`]
- **Branch / Commit:** `main` / [isi hash commit pertama]
- **File yang Dibuat/Diubah:** `README.md`, `ketentuan/aturan-proyek.md`, `ketentuan/arsitektur-model.md`, `ketentuan/ketentuan-prompt.md`, `logs/README.md`, `logs/TEMPLATE_LOG.md`, `outputs/EKSPERIMEN.md`, `.gitignore`

---

## KRONOLOGI PROMPT & RESPONS

### 1. TAHAP INISIASI (Meminta Kode Awal)

- **Prompt Kelompok:**
  > "saya akan mengerjakan vibe coding di folder D:\vibe code tolong baca dulu ketentuannya. untuk topiknya saya memilih nlp dan mini gpt. untuk datasetnya saya menggunakan https://huggingface.co/datasets/indonesian-nlp/wikipedia-id/commits/main/data. untuk collabnya saya menggunakan github. tolong buatkan aturannya untuk vibecode ini agar bisa di dokumentasikan serta lognya"
- **Alasan Khusus:** [DIISI KELOMPOK, contoh: menetapkan aturan dan format log sejak awal agar seluruh interaksi berikutnya terdokumentasi konsisten sesuai rubrik]
- **Output Model:**
  - LLM membaca `ketentuan.pdf` (instruksi, job desk, pilihan arsitektur, rubrik, template log).
  - Versi awal membuat banyak folder (`docs/`, `chat_exports/`, `reports/`, `notebooks/`, `data/`, `checkpoints/`, `.github/`).
  - **Prompt lanjutan:** "buat lebih simple lagi foldernya agar tidak terlalu banyak folder, dan hanya yang diperlukan aja"
  - Versi final disederhanakan menjadi 3 folder: `logs/`, `src/`, `outputs/`. Aturan tim dan aturan Git digabung ke `README.md`, aturan LLM di `CLAUDE.md`, dan ekspor chat disimpan di `logs/`.
  - **Prompt lanjutan:** "tolong buat juga tutorial setiap foldernya di readme"
  - Menambahkan bagian "Tutorial Setiap Folder" di `README.md`: cara memakai `CLAUDE.md`, langkah mengisi log di `logs/`, usulan isi `src/`, pencatatan hasil di `outputs/`, dan penjelasan `data/`.
  - **Prompt lanjutan:** "bentar, mulai dari awal, karena saya anggota 1, apa aja yang diperlukan untuk struktur modelnya, folder ketentuan, folder log dan file readme untuk menjelaskan alur pengerjaan untuk semua anggota agar mudah dipahami, kemudian ketentuan promptnya"
  - Struktur disusun ulang: folder `ketentuan/` (berisi `ketentuan.pdf`, `aturan-proyek.md`, `arsitektur-model.md`, `ketentuan-prompt.md`), `logs/`, `src/`, `outputs/`.
  - `arsitektur-model.md`: diagram Mini-GPT, 9 komponen beserta shape tensornya, hyperparameter baseline, kontrak antar file `src/`, urutan membangun model, dan sanity check.
  - `ketentuan-prompt.md`: aturan dasar, Prompt Pembuka, struktur K-T-B-F-U, 8 jenis prompt, contoh prompt per anggota, template debugging, dan prompt yang dilarang.
  - `README.md` ditulis ulang: tahapan pengerjaan (data & model paralel), checklist per anggota, siklus kerja 8 langkah, dan panduan per folder.
  - **Prompt lanjutan:** "untuk file claudenya dihapus aja, karena llm yang akan saya gunakan dengan anggota tim akan berbeda"
  - `CLAUDE.md` dihapus. Aturan untuk LLM cukup lewat **Prompt Pembuka** di `ketentuan/ketentuan-prompt.md`, yang berlaku untuk LLM apa pun. Semua referensi ke Claude Code di README, aturan, dan template log diganti menjadi umum.
  - **Prompt lanjutan:** "ini bisa dijadiin 1 sesi aja ga? jadi ketentuannya bebas mau berapa sesi, dan sesi tsb menjelaskan tentang apa aja"
  - Aturan diperbarui: jumlah sesi bebas, satu sesi = satu file log. Template log mendapat field **Cakupan Sesi** dan format `Bagian A/B/...` untuk sesi yang membahas banyak modul.
- **Keputusan Kelompok:** [DIISI KELOMPOK: diterima / dimodifikasi apa]

### 2. TAHAP PENANGANAN EROR / DEBUGGING

Tidak ada error pada sesi ini.

---

## RINGKASAN SESI

- **Hasil akhir:** Struktur repo dan aturan dokumentasi siap. Repo belum di-push ke GitHub.
- **Cara verifikasi:** Cek struktur folder sesuai `README.md`.
- **Pelajaran / konsep yang dipahami:** [DIISI KELOMPOK]
- **Tindak lanjut:**
  1. Isi nama anggota/NIM/akun GitHub di `README.md`.
  2. Buat repo GitHub, push commit pertama, undang anggota, aktifkan branch protection.
  3. Sesi berikutnya (Anggota 2): subset dataset `wikipedia-id` + tokenizer.

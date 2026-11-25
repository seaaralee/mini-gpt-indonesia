# Mini-GPT Bahasa Indonesia — Vibe Coding from Scratch

Kita membangun **Mini-GPT**, model bahasa kecil yang belajar menebak karakter berikutnya dari teks Wikipedia Bahasa Indonesia. Model ini dibuat **dari nol** bersama LLM, dan setiap percakapan dengan LLM **dicatat di log**.

- **Model:** decoder-only Transformer (detail: [ketentuan/arsitektur-model.md](ketentuan/arsitektur-model.md))
- **Dataset:** [`indonesian-nlp/wikipedia-id`](https://huggingface.co/datasets/indonesian-nlp/wikipedia-id)
- **Framework:** PyTorch · **Kolaborasi:** GitHub · **Training:** Google Colab / GPU lokal

## Anggota

| No | Nama | NIM | Peran | GitHub |
|---|---|---|---|---|
| 1 | ... | ... | **Ketua**: Prompt Engineer & Arsitektur Model | @... |
| 2 | ... | ... | Data Pipeline & Preprocessing | @... |
| 3 | ... | ... | Training Loop & Hyperparameter Tuning | @... |
| 4 | ... | ... | Dokumentasi & Penanganan Error | @... |

## Isi Repo

```
vibe code/
├── README.md                    ← BACA INI DULU: alur kerja semua anggota
├── ketentuan/
│   ├── ketentuan.pdf            ← panduan resmi dari dosen
│   ├── aturan-proyek.md         ← larangan, aturan log, aturan GitHub, rubrik
│   ├── arsitektur-model.md      ← rancangan model + kontrak antar file
│   └── ketentuan-prompt.md      ← cara menulis prompt + contoh per anggota
├── logs/
│   ├── README.md                ← daftar semua log
│   ├── TEMPLATE_LOG.md          ← template log (salin setiap sesi)
│   └── ...                      ← file log & ekspor chat
├── src/                         ← kode program (dibuat bertahap)
└── outputs/
    └── EKSPERIMEN.md            ← catatan hasil training + grafik
```

**Wajib dibaca semua anggota sebelum mulai:** `ketentuan/aturan-proyek.md` → `ketentuan/arsitektur-model.md` (bagian 4) → `ketentuan/ketentuan-prompt.md`.

---

## Alur Pengerjaan

### Gambaran Tahapan

```
Tahap 0  Persiapan        ── Anggota 1: repo, arsitektur, config.py
            │
            ├──────────────────────────────┐
Tahap 1  Data (Anggota 2)          Tahap 2  Model (Anggota 1)      ← dikerjakan PARALEL
         data.py                            model.py
            │                               │
            └──────────────┬────────────────┘
Tahap 3  Training (Anggota 3)       ── train.py, grafik loss
            │
Tahap 4  Tuning & Generate          ── Anggota 3 (+1), generate.py
            │
Tahap 5  Laporan & Presentasi       ── Anggota 4 (+ semua)

Sepanjang proyek: Anggota 4 memantau log & membantu setiap error.
```

Tahap 1 dan 2 bisa berjalan bersamaan karena sudah ada **kontrak** (nama fungsi dan bentuk data) di `ketentuan/arsitektur-model.md` bagian 4.

### Tugas Setiap Anggota

**Anggota 1: Ketua, Prompt Engineer & Arsitektur**
- [ ] Buat repo GitHub, undang anggota, aktifkan proteksi branch `main`
- [ ] Finalkan `ketentuan/arsitektur-model.md` dan `ketentuan/ketentuan-prompt.md`
- [ ] `src/config.py` (hyperparameter)
- [ ] `src/model.py` (attention → multi-head → feedforward → blok → GPT → generate)
- [ ] Review Pull Request semua anggota agar kodenya konsisten dengan arsitektur

**Anggota 2: Data**
- [ ] Ambil subset `wikipedia-id` (±5.000 artikel), catat revisi dataset
- [ ] Bersihkan teks, buat `CharTokenizer` (encode/decode/save/load)
- [ ] `get_batch(split)` → `x, y` berbentuk `(B, T)`
- [ ] Laporkan ukuran vocab dan jumlah karakter train/val

**Anggota 3: Training & Tuning**
- [ ] `src/train.py`: training loop, evaluasi, checkpoint, grafik loss
- [ ] Jalankan baseline, lalu minimal 3 eksperimen tuning (lr, batch size, ukuran model, dropout)
- [ ] Catat setiap run di `outputs/EKSPERIMEN.md`
- [ ] `src/generate.py` (bersama Anggota 1)

**Anggota 4: Dokumentasi & Error**
- [ ] Pastikan setiap sesi LLM punya log yang lengkap, dan rapikan `logs/README.md`
- [ ] Bantu ubah error menjadi prompt debugging yang baik (template di `ketentuan-prompt.md` bagian 6)
- [ ] Kumpulkan grafik dan contoh teks hasil generate
- [ ] Susun laporan akhir dan bahan presentasi

---

## Siklus Kerja Setiap Tugas (diulang untuk setiap modul)

```
1. Ambil update      git pull origin main
2. Buat branch       git checkout -b model/attention
3. Buat file log     cp logs/TEMPLATE_LOG.md logs/2026-11-28_01_attention.md
4. Vibe coding       chat baru di LLM pilihanmu → Prompt Pembuka → prompt modul (ketentuan-prompt.md)
5. Uji & pahami      jalankan, cek shape/hasil; kalau error → prompt debugging
6. Isi log           prompt apa adanya, error utuh, solusi; ekspor chat ke logs/
7. Commit            git add . && git commit -m "feat: causal self-attention" -m "Log: logs/2026-11-28_01_attention.md"
8. Pull Request      git push -u origin model/attention → buka PR → di-review → merge
```

### Panduan Singkat per Folder

| Folder/File | Kapan dipakai | Cara pakai |
|---|---|---|
| `ketentuan/` | Sebelum mulai & saat ragu | Baca aturannya. Hanya Anggota 1 yang mengubah arsitektur, setelah disepakati kelompok |
| `logs/` | **Setiap** sesi LLM | Salin template → isi → ekspor chat → tambah baris di `logs/README.md` |
| `src/` | Saat membuat kode | Satu file per modul, ikuti kontrak di `arsitektur-model.md` |
| `outputs/` | Setiap training | Tambah baris di `EKSPERIMEN.md`. Grafik di-commit, checkpoint tidak |

## Menjalankan Proyek (setelah kode selesai)

```bash
git clone https://github.com/<akun>/<repo>.git
cd <repo>
pip install torch datasets matplotlib
python src/train.py        # melatih model
python src/generate.py     # membuat teks
```

Di Google Colab, jalankan perintah yang sama dengan awalan `!` dan pilih runtime GPU.

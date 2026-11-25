# Ketentuan Prompt

Rubrik **"Kualitas & Orisinalitas Vibe Coding" (30%)** dinilai dari cara kita mengarahkan LLM dan **variasi prompt**. Semua anggota wajib mengikuti aturan ini.

## 1. Aturan Dasar

1. **Mulai setiap chat baru** dengan *Prompt Pembuka* (bagian 2). Setiap anggota boleh memakai LLM yang berbeda (ChatGPT, Claude, Gemini, dll.), tetapi Prompt Pembuka-nya harus sama agar semua LLM mengikuti aturan dan arsitektur yang sama. Catat nama LLM yang dipakai di log.
2. **Satu prompt = satu modul kecil.** Satu sesi boleh berisi banyak prompt, tetapi setiap prompt tetap meminta satu bagian saja. ❌ "Buatkan kode GPT lengkap." ✅ "Buatkan satu head causal self-attention."
3. **Selalu sertakan konteks**: shape tensor, nama fungsi dari kontrak di `arsitektur-model.md`, dan batasan.
4. **Minta penjelasan**, jangan hanya kode. Kita harus bisa menjelaskannya saat presentasi.
5. **Error ditempel utuh** (seluruh traceback) bersama potongan kode yang bermasalah.
6. **Jangan minta kode dari sumber tertentu** ("kasih kode nanoGPT", "salin dari repo X").
7. **Catat setiap prompt apa adanya** di log (`logs/`). Jangan dirapikan atau diubah setelahnya.
8. Bahasa prompt: Bahasa Indonesia (istilah teknis boleh dalam bahasa Inggris).

## 2. Prompt Pembuka (salin di awal setiap chat)

```
Kamu adalah asisten pemrograman untuk proyek kuliah kelompok kami.
Proyek: Mini-GPT (decoder-only Transformer) dari nol dengan PyTorch untuk
memprediksi karakter berikutnya pada teks Bahasa Indonesia
(dataset: indonesian-nlp/wikipedia-id dari Hugging Face).

Aturan:
- Tulis kode dari prinsip dasar. Jangan menyalin dari tutorial/repo terkenal
  (nanoGPT, minGPT, dll).
- Dilarang memakai nn.Transformer, nn.MultiheadAttention,
  F.scaled_dot_product_attention, dan model/tokenizer pretrained.
- Kode harus modular dan kecil. Struktur: src/config.py, src/data.py,
  src/model.py, src/train.py, src/generate.py.
- Jelaskan setiap bagian dalam Bahasa Indonesia, termasuk shape tensor (B, T, C).
- Sertakan cara menguji kode yang kamu berikan.

Hyperparameter awal: block_size=128, n_layer=4, n_head=4, n_embd=256,
dropout=0.1, batch_size=64, lr=3e-4 (AdamW).

Saya adalah [Anggota X - Peran]. Tugas saya di sesi ini: [target modul].
```

## 3. Struktur Prompt yang Baik (K-T-B-F-U)

| Bagian | Isi | Contoh |
|---|---|---|
| **K**onteks | Posisi modul di arsitektur | "Ini untuk `src/model.py`, dipakai oleh blok Transformer." |
| **T**ugas | Apa yang dibuat | "Buat kelas `Head` untuk satu head causal self-attention." |
| **B**atasan | Input/output, larangan | "Input `(B,T,C)`, output `(B,T,hs)`. Tanpa `nn.MultiheadAttention`." |
| **F**ormat | Bentuk jawaban | "Kode + penjelasan per baris penting + diagram shape." |
| **U**ji | Cara verifikasi | "Sertakan test bahwa token masa depan tidak memengaruhi output." |

## 4. Jenis Prompt yang Wajib Dipakai (Variasi)

Setiap anggota minimal memakai **4 jenis berbeda** selama proyek. Tulis jenisnya di log.

| Jenis | Kapan | Contoh |
|---|---|---|
| **Konsep** | Sebelum menulis kode | "Jelaskan kenapa skor attention dibagi √hs. Apa yang terjadi kalau tidak?" |
| **Inisiasi** | Membuat modul baru | (lihat contoh per anggota di bagian 5) |
| **Debugging** | Ada error | Template di bagian 6 |
| **Review kritis** | Setelah kode jalan | "Periksa kode attention ini. Apakah ada kebocoran informasi dari token masa depan? Apakah ada operasi yang tidak efisien?" |
| **Refactor** | Kode berantakan | "Pisahkan tokenizer dari fungsi get_batch supaya bisa diuji sendiri. Jangan ubah perilakunya." |
| **Pengujian** | Memastikan benar | "Buat test kecil: shape logits, loss awal ≈ ln(vocab), dan overfit 1 batch." |
| **Optimasi** | Tuning hasil | "Val loss stagnan di 1.9 setelah 3000 iterasi (lr=3e-4, batch=64, dropout=0.1). Grafik terlampir. Apa 3 hal yang sebaiknya dicoba dulu, dan kenapa?" |
| **Perbandingan** | Memilih pendekatan | "Bandingkan tokenizer level karakter dan BPE sederhana untuk dataset ini: kelebihan, kekurangan, dan dampaknya ke ukuran model." |

## 5. Contoh Prompt Inisiasi per Anggota

**Anggota 1: Arsitektur & Model**
```
Untuk src/model.py, buatkan kelas Head: satu head causal self-attention.
Input x berbentuk (B, T, C) dengan C = n_embd, output (B, T, head_size).
Gunakan nn.Linear untuk key/query/value tanpa bias, mask segitiga bawah
dengan torch.tril yang didaftarkan sebagai buffer, softmax, lalu dropout.
Jelaskan alur shape-nya langkah demi langkah dan beri satu test yang
membuktikan posisi t tidak bisa melihat posisi t+1.
```

**Anggota 2: Data**
```
Untuk src/data.py, buat fungsi yang mengunduh N artikel pertama dari dataset
Hugging Face indonesian-nlp/wikipedia-id pada revisi tertentu (parameter),
lalu menggabungkan teksnya. Setelah itu buat kelas CharTokenizer: karakter
dengan frekuensi < 5 dijadikan <unk>, dengan method encode, decode, save, load.
Jelaskan pilihan pembersihan teks yang kamu lakukan. Jangan jalankan
unduhan penuh dataset.
```

**Anggota 3: Training**
```
Untuk src/train.py, buat training loop dengan AdamW. Pakai GPT dari
src/model.py (forward mengembalikan logits, loss) dan get_batch(split) dari
src/data.py. Setiap eval_interval, hitung rata-rata train dan val loss
selama eval_iters batch dengan torch.no_grad dan model.eval(). Simpan
riwayat loss, buat grafik ke outputs/run-XXX_loss.png, dan simpan checkpoint.
Jelaskan kenapa perlu model.eval() saat evaluasi.
```

**Anggota 4: Dokumentasi & Error**
```
Berikut traceback error dari train.py dan potongan kodenya. Jelaskan akar
masalahnya dalam bahasa yang mudah dipahami, berikan perbaikan minimal,
dan beri tahu cara mencegah error sejenis. [traceback + kode]
```

## 6. Template Prompt Debugging

```
Saya mendapat error saat menjalankan [file/perintah].

Error lengkap:
<tempel seluruh traceback di sini>

Kode yang bermasalah:
<tempel fungsi/kelas terkait>

Yang sudah saya coba: [kalau ada]
Shape yang saya harapkan: [mis. x (64, 128, 256)]

Tolong jelaskan (1) penyebab error, (2) perbaikan minimal,
(3) kenapa perbaikan itu benar.
```

## 7. Prompt yang Dilarang / Dihindari

| ❌ Jangan | Kenapa | ✅ Ganti dengan |
|---|---|---|
| "Buatkan GPT lengkap dari awal sampai training" | Tidak modular, log tidak bermakna, sulit dipahami | Pecah per komponen (urutan di `arsitektur-model.md`) |
| "Kasih kode nanoGPT/minGPT" | Melanggar larangan copy-paste | Minta dibangun dari konsep |
| "Error, benerin" (tanpa traceback) | LLM menebak-nebak | Pakai template debugging |
| "Kenapa loss jelek?" | Tanpa data | Sertakan nilai loss, hyperparameter, grafik |
| Menerima kode tanpa membacanya | Tidak bisa dijelaskan saat presentasi | Minta penjelasan, lalu uji sendiri |

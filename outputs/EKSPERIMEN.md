# Catatan Eksperimen Training

Isi satu baris setiap kali menjalankan training (termasuk run yang gagal, karena itu juga bukti proses). Simpan grafik di `outputs/<run-id>_loss.png`.

**Dataset:** `indonesian-nlp/wikipedia-id`, revisi `[commit hash]`, subset `[jumlah artikel / ukuran MB]`, split train/val `[90/10]`, seed `[42]`
**Tokenizer:** `[char-level / BPE, vocab_size=...]`

| Run ID | Tanggal | Anggota | n_layer | n_head | n_embd | block_size | batch | lr | dropout | steps/epoch | Train loss | Val loss | Val PPL | Waktu & GPU | Log | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run-001 | | | | | | | | | | | | | | | | baseline |

## Contoh Hasil Generate

| Run ID | Prompt awal | Temperature / top-k | Output |
|---|---|---|---|
| | "Indonesia adalah" | | |

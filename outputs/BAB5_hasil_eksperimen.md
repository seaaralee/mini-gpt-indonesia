# BAB 5 — Hasil Eksperimen Mini-GPT Bahasa Indonesia

Seluruh angka pada bab ini diambil dari file di `outputs/` (CSV metrik, `hyperparameter_comparison.csv`, log, dan checkpoint). Tidak ada angka yang ditulis manual.

## 5.1 Konfigurasi Pelatihan

**Arsitektur** (`src/config.py`, `src/model.py`): decoder-only Transformer, `n_layer` 4, `n_head` 4, `n_embd` 256, `block_size` 128, `dropout` 0,1, tokenizer karakter (`CharTokenizer`, `min_freq` 5), `vocab_size` 146. Jumlah parameter 3.264.146.

**Dataset** (`src/data.py`): `indonesian-nlp/wikipedia-id`, revisi `518f9a8c7e17e058385fdb60a4f18977986759a3`, 5.000 artikel (±1,6 MB teks). Pembagian train/validasi 90/10 pada tingkat karakter.
- Train: 1.460.738 token
- Validasi: 162.305 token
- Proporsi `<unk>` pada data fine-tune: 0,0418%

**Optimasi** (`src/train.py`): AdamW dengan weight decay 0,1, gradient clipping norm 1,0, seed 42, loss cross-entropy yang ditulis sendiri (`cross_entropy_kustom`). Satu epoch = 356 langkah pada batch 32 atau 178 langkah pada batch 64 (batch 128: 89 langkah).

**Konfigurasi final** (checkpoint `outputs/checkpoints/best_ckpt.pt`, run `ft-003`):
- Titik awal: `outputs/tuning_5ep/checkpoints/tune-bs32-lr0.001.pt` (epoch 5)
- Learning rate 1e-3, batch 32, dropout 0,1
- Maksimal 20 epoch, early stopping patience 3 berdasarkan validation loss
- Berhenti pada epoch 19 (run). Checkpoint terbaik pada epoch 16 run, atau epoch 21 jika dihitung dari titik awal tuning.

## 5.2 Eksperimen Hyperparameter

**Baseline** (`run-001`): lr 3e-4, batch 64, 5 epoch dari awal. Val loss terbaik 1,6475 (PPL 5,19).

**Grid tuning** (lr {1e-4, 3e-4, 1e-3} × batch {32, 64, 128}), 5 epoch per kombinasi. Urutan dari val PPL terbaik:

| Run | Batch | LR | Val loss terbaik | Val PPL terbaik |
|---|---|---|---|---|
| tune-bs32-lr0.001 | 32 | 1e-3 | 1,5387 | **4,66** |
| tune-bs32-lr0.0003 | 32 | 3e-4 | 1,5532 | 4,73 |
| tune-bs64-lr0.001 | 64 | 1e-3 | 1,5919 | 4,91 |
| tune-bs64-lr0.0003 | 64 | 3e-4 | 1,6475 | 5,19 |
| tune-bs128-lr0.001 | 128 | 1e-3 | 1,7639 | 5,84 |
| tune-bs128-lr0.0003 | 128 | 3e-4 | 1,8148 | 6,14 |
| tune-bs32-lr0.0001 | 32 | 1e-4 | 1,8793 | 6,55 |
| tune-bs64-lr0.0001 | 64 | 1e-4 | 2,0384 | 7,68 |
| tune-bs128-lr0.0001 | 128 | 1e-4 | 2,2247 | 9,25 |

Grid yang sama dengan 2 epoch juga tersedia (`outputs/tuning/`). Urutan teratas tetap sama: batch 32 dengan lr 1e-3 terbaik.

**Fine-tuning dari titik awal tuning terbaik:**

| Run | Epoch dijalankan | Epoch terbaik (total) | Train loss terbaik | Val loss terbaik | Val PPL terbaik |
|---|---|---|---|---|---|
| ft-001 (dari run-001, lr 1e-4, batch 64) | 1 | 6 | 1,6203 | 1,5780 | 4,85 |
| ft-002 (lr 1e-3, batch 32, 10 epoch) | 10 | 15 | 1,3038 | 1,3878 | 4,01 |
| **ft-003 (lr 1e-3, batch 32, early stopping)** | 19 | **21** | 1,2490 | **1,3490** | **3,85** |

Semua baris ada di `outputs/hyperparameter_comparison.csv` (22 run).

## 5.3 Grafik Metrik

Grafik utama: `outputs/ft-003_train_val_loss_300dpi.png` (300 DPI, 3600 × 1440 px). Grafik menampilkan train loss dan validation loss per epoch, serta penanda epoch terbaik (epoch 16 run).

Metrik per epoch: `outputs/runs/ft-003_metrics.csv` (19 baris). Kolom: `run_id, epoch, steps, lr, batch_size, train_loss, val_loss, val_ppl, waktu_detik`.

**Konvergensi dan overfitting:**
- Train loss turun dari 1,5052 (epoch 1) ke 1,2259 (epoch 19).
- Validation loss turun dari 1,4753 (epoch 1) ke 1,3490 (epoch 16). Antara epoch 11 dan 19, val loss berada di rentang 1,349–1,373, dengan fluktuasi sekitar ±0,01.
- Gap train–validasi dengan dropout mati, diukur pada checkpoint terbaik (`src/analisis.py diagnosa`): train 1,1655 dan validasi 1,3520. Gap ini membesar dari 0,06 (checkpoint epoch 5 tuning) ke 0,15 (ft-002) dan 0,19 (ft-003). Ini indikasi overfitting.
- Kesimpulan: model mendekati plateau dari epoch 11 sampai 16. Setelah itu val loss tidak membaik selama 3 epoch dan early stopping berhenti di epoch 19. Training tambahan tidak dianjurkan karena gap membesar.

**Mengapa val loss kadang lebih rendah dari train loss (pada log):**
- Train loss dicatat saat model mode train dengan dropout 0,1 aktif, dan dirata-ratakan selama epoch (`train.py`, baris penjumlahan `loss.item()`).
- Val loss dihitung dengan `model.eval()` (dropout mati) di akhir epoch (`estimate_loss`).
- Pada checkpoint yang sama, dropout menambah 0,07 pada train loss (1,5382 dengan dropout vs 1,4643 tanpa dropout). Inilah sebab val lebih rendah pada tahap awal dan tengah training.

**Pesan error:** tidak ada error pada training `ft-003`. Error yang pernah muncul selama pengerjaan (dependensi belum terpasang, folder `outputs/tuning` belum ada) dicatat di `notebooks/hasil_akhir.ipynb` bagian 4 dan di `logs/2026-11-27_03_train-finetune.md`.

## Sample Generate (checkpoint final)

`outputs/samples/final_ft-003_generate.txt`: 5 prompt Bahasa Indonesia, `temperature` 0,8, `top_k` 10, 200 token baru, seed 42. Teks dihasilkan model. Kualitas belum koheren: relevansi dan struktur kalimat masih rendah, sesuai batas model karakter kecil dengan 1,6 MB data.

## Lokasi file
- Checkpoint final: `outputs/checkpoints/best_ckpt.pt` (salinan `ft-003_best.pt`)
- Checkpoint ft-003: `outputs/checkpoints/ft-003_best.pt`
- Arsip ft-002: `outputs/checkpoints/archive/best_ft-002.pt`
- CSV metrik ft-003: `outputs/runs/ft-003_metrics.csv`
- CSV perbandingan: `outputs/hyperparameter_comparison.csv`
- Log ft-003: `outputs/runs/ft-003_stdout.log`
- Grafik: `outputs/ft-003_train_val_loss_300dpi.png`, `outputs/perbandingan_hyperparameter_5ep.png`

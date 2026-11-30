# Catatan Eksperimen Training

Isi satu baris setiap kali menjalankan training (termasuk run yang gagal, karena itu juga bukti proses). Simpan grafik di `outputs/<run-id>_loss.png`.

**Dataset:** `indonesian-nlp/wikipedia-id`, revisi `518f9a8c7e17e058385fdb60a4f18977986759a3`, subset 5.000 artikel / ±1,6 MB teks, split train/val `[90/10]`, seed `[42]`
**Tokenizer:** char-level, vocab_size=146 (min_freq=5)

| Run ID | Tanggal | Anggota | n_layer | n_head | n_embd | block_size | batch | lr | dropout | steps/epoch | Train loss | Val loss | Val PPL | Waktu & GPU | Log | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run-001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 3e-4 | 0.1 | 178 | 1.7239 | 1.6475 | 5.19 | ±1758 s, CPU (torch 2.15.0+cpu) | `outputs/runs/run-001_stdout.log`, `outputs/runs/run-001_metrics.csv` | baseline, 5 epoch, AdamW wd=0.1, grad clip 1.0, loss dan PPL di epoch 5; val loss turun tiap epoch (2.377 → 1.648) |
| ft-001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 1e-4 | 0.1 | 178 | 1.6203 | 1.5780 | 4.85 | ±350 s, CPU | `outputs/runs/ft-001_stdout.log`, `outputs/runs/ft-001_metrics.csv` | fine-tune 1 epoch dari run-001 pada korpus yang sama (uji integrasi, bukan domain baru); val loss sebelum fine-tune 1.6348 (PPL 5.13) |
| ft-002 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 1e-3 | 0.1 | 356 | 1.3038 | 1.3878 | 4.01 | ±3619 s, CPU | `outputs/runs/ft-002_stdout.log`, `outputs/runs/ft-002_metrics.csv` | fine-tune 10 epoch dari `tune-bs32-lr0.001` (epoch 5), tanpa early stopping; val loss terbaik di epoch 10 run (total 15); checkpoint dipindah ke `outputs/checkpoints/archive/best_ft-002.pt` |
| ft-003 | 2026-11-29 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 1e-3 | 0.1 | 356 | 1.2490 | 1.3490 | 3.85 | ±15267 s, CPU | `outputs/runs/ft-003_stdout.log`, `outputs/runs/ft-003_metrics.csv`, grafik `outputs/ft-003_train_val_loss_300dpi.png` | fine-tune dari `tune-bs32-lr0.001` (epoch 5), maks 20 epoch, early stopping patience 3; berhenti di epoch 19, terbaik di epoch 16 run (total 21); epoch 1–10 identik dengan ft-002 (reproduksi); checkpoint terbaik `outputs/checkpoints/ft-003_best.pt` (salinan `best_ckpt.pt`) |

### Tuning learning rate × batch size (grid 3 × 3, 2 epoch per kombinasi)

Semua kombinasi memakai seed 42, weight_decay 0.1, grad clip 1.0, dan arsitektur baseline. Nilai di bawah adalah epoch terakhir (epoch 2). Ringkasan: `outputs/tuning/tuning_results.csv`. Batch 32 dan 64 dijalankan pada proses pertama (grid awal 2 × 3), batch 128 ditambahkan kemudian dan dijalankan terpisah; tidak ada kombinasi yang diulang.

| Run ID | Tanggal | Anggota | n_layer | n_head | n_embd | block_size | batch | lr | dropout | steps/epoch | Train loss | Val loss | Val PPL | Waktu & GPU | Log | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tune-bs32-lr0.0001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 1e-4 | 0.1 | 356 | 2.3618 | 2.2346 | 9.34 | CPU, ±300–430 s/epoch | `outputs/tuning/tune-bs32-lr0.0001_metrics.csv` | |
| tune-bs32-lr0.0003 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 3e-4 | 0.1 | 356 | 2.0943 | 1.8956 | 6.66 | CPU, ±300–430 s/epoch | `outputs/tuning/tune-bs32-lr0.0003_metrics.csv` | |
| tune-bs32-lr0.001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 1e-3 | 0.1 | 356 | 2.0594 | 1.8643 | **6.45** | CPU, ±300–430 s/epoch | `outputs/tuning/tune-bs32-lr0.001_metrics.csv` | **terbaik** (val PPL terendah) |
| tune-bs64-lr0.0001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 1e-4 | 0.1 | 178 | 2.4405 | 2.3800 | 10.81 | CPU, ±330–430 s/epoch | `outputs/tuning/tune-bs64-lr0.0001_metrics.csv` | |
| tune-bs64-lr0.0003 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 3e-4 | 0.1 | 178 | 2.2806 | 2.0930 | 8.11 | CPU, ±330–430 s/epoch | `outputs/tuning/tune-bs64-lr0.0003_metrics.csv` | sama dengan epoch 2 run-001 (seed & config sama) |
| tune-bs64-lr0.001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 1e-3 | 0.1 | 178 | 2.2771 | 2.0919 | 8.10 | CPU, ±330–430 s/epoch | `outputs/tuning/tune-bs64-lr0.001_metrics.csv` | |
| tune-bs128-lr0.0001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 128 | 1e-4 | 0.1 | 89 | 2.5225 | 2.4547 | 11.64 | CPU, ±540–680 s/epoch | `outputs/tuning/tune-bs128-lr0.0001_metrics.csv` | |
| tune-bs128-lr0.0003 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 128 | 3e-4 | 0.1 | 89 | 2.4144 | 2.3470 | 10.45 | CPU, ±540–680 s/epoch | `outputs/tuning/tune-bs128-lr0.0003_metrics.csv` | |
| tune-bs128-lr0.001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 128 | 1e-3 | 0.1 | 89 | 2.4576 | 2.3806 | 10.81 | CPU, ±500–600 s/epoch | `outputs/tuning/tune-bs128-lr0.001_metrics.csv` | |

Catatan: per epoch semua batch size melihat jumlah token yang sama, jadi batch 128 hanya mendapat 89 update per epoch dibanding 356 untuk batch 32. Perbandingan dengan 2 epoch ini menguntungkan batch kecil; hasil 5 epoch bisa berbeda.

### Tuning learning rate × batch size (grid 3 × 3, 5 epoch per kombinasi)

Pengaturan sama dengan tuning 2 epoch di atas, hanya jumlah epoch 5. Nilai adalah epoch terakhir (epoch 5), kecuali kolom Val PPL terbaik yang diambil dari epoch terbaik. Ringkasan: `outputs/tuning_5ep/tuning_results.csv`. Folder terpisah, tidak menimpa hasil 2 epoch. Log: `outputs/tuning_5ep/tuning_stdout.log`.

| Run ID | Tanggal | Anggota | n_layer | n_head | n_embd | block_size | batch | lr | dropout | steps/epoch | Train loss | Val loss | Val PPL | Waktu & GPU | Log | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tune5-bs32-lr0.0001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 1e-4 | 0.1 | 356 | 1.9809 | 1.8793 | 6.55 | CPU, total 4146 s | `outputs/tuning_5ep/tune-bs32-lr0.0001_metrics.csv` | |
| tune5-bs32-lr0.0003 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 3e-4 | 0.1 | 356 | 1.6130 | 1.5532 | 4.73 | CPU, total 3682 s | `outputs/tuning_5ep/tune-bs32-lr0.0003_metrics.csv` | |
| **tune5-bs32-lr0.001** | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 32 | 1e-3 | 0.1 | 356 | 1.5684 | 1.5387 | **4.66** | CPU, total 3214 s | `outputs/tuning_5ep/tune-bs32-lr0.001_metrics.csv` | **terbaik** (val PPL terendah, 5 epoch) |
| tune5-bs64-lr0.0001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 1e-4 | 0.1 | 178 | 2.1475 | 2.0384 | 7.68 | CPU, total 2095 s | `outputs/tuning_5ep/tune-bs64-lr0.0001_metrics.csv` | |
| tune5-bs64-lr0.0003 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 3e-4 | 0.1 | 178 | 1.7239 | 1.6475 | 5.19 | CPU, total 2052 s | `outputs/tuning_5ep/tune-bs64-lr0.0003_metrics.csv` | sama dengan run-001 (seed & config sama) |
| tune5-bs64-lr0.001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 64 | 1e-3 | 0.1 | 178 | 1.6564 | 1.5919 | 4.91 | CPU, total 2076 s | `outputs/tuning_5ep/tune-bs64-lr0.001_metrics.csv` | |
| tune5-bs128-lr0.0001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 128 | 1e-4 | 0.1 | 89 | 2.3109 | 2.2247 | 9.25 | CPU, total 2614 s | `outputs/tuning_5ep/tune-bs128-lr0.0001_metrics.csv` | |
| tune5-bs128-lr0.0003 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 128 | 3e-4 | 0.1 | 89 | 1.9258 | 1.8148 | 6.14 | CPU, total 2686 s | `outputs/tuning_5ep/tune-bs128-lr0.0003_metrics.csv` | |
| tune5-bs128-lr0.001 | 2026-11-27 | Anggota 3 | 4 | 4 | 256 | 128 | 128 | 1e-3 | 0.1 | 89 | 1.8706 | 1.7639 | 5.84 | CPU, total 2403 s | `outputs/tuning_5ep/tune-bs128-lr0.001_metrics.csv` | |

Catatan: `tune5-bs64-lr0.0003` identik dengan `run-001` (train loss 1.7239, val loss 1.6475, val PPL 5.19), jadi tuning dan baseline konsisten.

## Contoh Hasil Generate

Dari checkpoint baseline `run-001` (`outputs/checkpoints/ckpt.pt`), `temperature=0.8`, `top_k=10`, 200 token baru, `torch.manual_seed(42)`. Kualitas masih rendah (wajar untuk val PPL 5.19 dan model kecil).

| Run ID | Prompt awal | Temperature / top-k | Output |
|---|---|---|---|
| run-001 | "Indonesia adalah" | 0.8 / 10 | Indonesia adalah seorang membangkan paling tanduk penanggan pertama di dari kecamatan Provik, dan Priara, Jepang, Kepuncil, Bangerakan Sekapunga Ketera, Kelimat, Asendormatian.⏎⏎Dalam kontrikusi adalah sebuah besar k |
| run-001 | "Jakarta merupakan" | 0.8 / 10 | Jakarta merupakan bagian dari ordo Diptera, kelas Insecta, filum Arthropoda, dan kingdom Animalia.⏎⏎Dia adalah kecamatan, kelas Insecta, yang disarakan ditembuat dari oleh Putrovonsi di Antrikasi oleh Sallah sebagai K |

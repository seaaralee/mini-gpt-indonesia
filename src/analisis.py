"""Audit hasil training Mini-GPT (Anggota 3).

Fungsi di sini hanya membaca checkpoint dan CSV yang sudah ada, lalu menghitung ulang
loss dengan cara yang terkontrol. Tidak ada angka yang dikarang.

Jalankan dari root repo:
    python src/analisis.py diagnosa --ckpt outputs/tuning_5ep/checkpoints/tune-bs32-lr0.001.pt
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402
from config import GPTConfig, TrainConfig  # noqa: E402
from data import prepare_data  # noqa: E402
from model import GPT  # noqa: E402
from train import REVISI_DATASET, ambil_teks, cross_entropy_kustom, muat_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def loss_split(model: GPT, split: str, iters: int, mode: str) -> float:
    """Rata-rata loss pada split 'train' atau 'val'.

    mode 'eval'  : model.eval(), dropout mati (cara evaluasi di train.py).
    mode 'train' : model.train(), dropout aktif (cara loss dicatat saat training).
    """
    model.train(mode == "train")
    total = 0.0
    for _ in range(iters):
        x, y = data.get_batch(split)
        logits, _ = model(x)
        total += cross_entropy_kustom(logits, y).item()
    model.eval()
    return total / iters


def diagnosa(ckpt_path: Path, iters: int = 200, seed: int = 42) -> dict:
    """Mengukur sebab val loss < train loss pada checkpoint yang sama.

    Empat ukuran:
      train_eval   : loss train, dropout mati          -> pembanding adil untuk val
      train_dropout: loss train, dropout aktif         -> sama dengan cara loss train dicatat
      val_eval     : loss val, dropout mati            -> angka di CSV
      val_dropout  : loss val, dropout aktif (sebagai kontrol)
    Jika train_eval ~ val_eval, gap tidak disebabkan oleh perbedaan data.
    Jika train_dropout > train_eval, dropout penyebab utama gap.
    """
    payload = muat_checkpoint(ckpt_path)
    model_cfg = GPTConfig(**payload["gpt_config"])
    train_cfg = TrainConfig(**{**payload["train_config"], "device": "cpu"})
    torch.manual_seed(seed)

    teks = ambil_teks(train_cfg.num_articles, REVISI_DATASET)
    prepare_data(teks, train_cfg, model_cfg, val_fraction=0.1)
    model = GPT(model_cfg)
    model.load_state_dict(payload["model_state"])

    hasil = {
        "checkpoint": str(ckpt_path),
        "epoch": payload["epoch"],
        "dropout": model_cfg.dropout,
        "train_eval": loss_split(model, "train", iters, "eval"),
        "train_dropout": loss_split(model, "train", iters, "train"),
        "val_eval": loss_split(model, "val", iters, "eval"),
        "val_dropout": loss_split(model, "val", iters, "train"),
    }
    for k in ("train_eval", "train_dropout", "val_eval", "val_dropout"):
        hasil[k + "_ppl"] = math.exp(hasil[k])
    return hasil


def tampilkan_diagnosa(h: dict) -> None:
    print(f"checkpoint : {h['checkpoint']}  (epoch {h['epoch']}, dropout {h['dropout']})")
    print(f"{'ukuran':<16}{'loss':>10}{'ppl':>10}")
    for k in ("train_eval", "train_dropout", "val_eval", "val_dropout"):
        print(f"{k:<16}{h[k]:>10.4f}{h[k + '_ppl']:>10.2f}")


def baca_csv(path: Path) -> list:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def gabung_lanjutan(sumber_awal: Path, sumber_lanjut: Path, keluaran: Path) -> list:
    """Menggabung riwayat training awal dan lanjutan menjadi satu CSV kronologis.

    Epoch lanjutan digeser sebesar jumlah epoch awal, sehingga grafik menampilkan
    epoch 1..N secara berurutan. Nilai angka tidak diubah sama sekali.
    """
    awal = baca_csv(sumber_awal)
    lanjut = baca_csv(sumber_lanjut)
    offset = len(awal)
    gabungan = []
    for r in awal:
        gabungan.append({**r, "fase": "awal"})
    for r in lanjut:
        gabungan.append({**r, "epoch": str(int(r["epoch"]) + offset), "fase": "lanjutan"})
    keluaran.parent.mkdir(parents=True, exist_ok=True)
    kolom = list(gabungan[0].keys())
    with keluaran.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(gabungan)
    return gabungan


def grafik_train_val(rows: list, png: Path, judul: str) -> None:
    """Grafik train vs validation loss dan val PPL dari baris CSV."""
    from train import simpan_grafik
    history = [{"epoch": int(r["epoch"]), "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]), "val_ppl": float(r["val_ppl"])}
               for r in rows]
    simpan_grafik(history, png, judul)


def grafik_perbandingan(tuning_csv: Path, png: Path, judul: str) -> None:
    """Bar chart val PPL terbaik untuk setiap kombinasi lr x batch size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(baca_csv(tuning_csv), key=lambda r: float(r["best_val_ppl"]))
    label = [f"bs{r['batch_size']}\nlr {float(r['learning_rate']):g}" for r in rows]
    nilai = [float(r["best_val_ppl"]) for r in rows]
    warna = ["tab:green" if i == 0 else "tab:blue" for i in range(len(rows))]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(label, nilai, color=warna)
    for i, v in enumerate(nilai):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("val perplexity terbaik (lebih kecil = lebih baik)")
    ax.set_title(judul)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Audit training Mini-GPT")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnosa", help="ukur gap train vs val pada satu checkpoint")
    d.add_argument("--ckpt", type=Path, required=True)
    d.add_argument("--iters", type=int, default=200)
    g = sub.add_parser("grafik", help="buat grafik dan CSV final dari riwayat yang ada")
    g.add_argument("--awal", type=Path, required=True)
    g.add_argument("--lanjut", type=Path, required=True)
    g.add_argument("--keluaran", type=Path, required=True)
    g.add_argument("--png", type=Path, required=True)
    g.add_argument("--judul", type=str, default="")
    perb = sub.add_parser("perbandingan", help="grafik perbandingan hyperparameter")
    perb.add_argument("--csv", type=Path, required=True)
    perb.add_argument("--png", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "diagnosa":
        tampilkan_diagnosa(diagnosa(args.ckpt, args.iters))
    elif args.cmd == "grafik":
        rows = gabung_lanjutan(args.awal, args.lanjut, args.keluaran)
        grafik_train_val(rows, args.png, args.judul or args.png.stem)
        print(f"CSV gabungan: {args.keluaran} ({len(rows)} epoch)")
    elif args.cmd == "perbandingan":
        grafik_perbandingan(args.csv, args.png, "Perbandingan lr x batch size (5 epoch)")
        print(f"grafik: {args.png}")


if __name__ == "__main__":
    main()

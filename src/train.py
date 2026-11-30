"""Training loop Mini-GPT (Anggota 3): epoch, AdamW, gradient clipping, validasi, perplexity,
checkpoint, CSV, grafik loss, dan tuning learning rate + batch size.

Jalankan dari root repo:
    python src/train.py                       # training baseline
    python src/train.py --tune                # grid search lr x batch_size
    python src/train.py --help                # daftar opsi

Modul ini memakai kontrak dari arsitektur-model.md:
    config.py -> GPTConfig, TrainConfig
    data.py   -> prepare_data, get_batch, CharTokenizer, load_text
    model.py  -> GPT (forward mengembalikan logits; loss dihitung di sini)
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402  (modul agar state global get_batch bisa diatur di finetune)
from config import GPTConfig, TrainConfig  # noqa: E402
from data import CharTokenizer, get_batch, load_text, prepare_data  # noqa: E402
from model import GPT  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
CHECKPOINT_DIR = OUTPUTS / "checkpoints"
RUNS_DIR = OUTPUTS / "runs"
TUNING_DIR = OUTPUTS / "tuning"
CACHE_DIR = ROOT / "data" / "cache"  # folder data/ sudah di .gitignore

# Commit hash dataset indonesian-nlp/wikipedia-id, diambil dari Hugging Face Hub
# (HfApi().dataset_info(...).sha) pada 2026-11-27. Dipakai agar eksperimen reprodusibel.
REVISI_DATASET = "518f9a8c7e17e058385fdb60a4f18977986759a3"

LR_GRID = [1e-4, 3e-4, 1e-3]         # kandidat learning rate untuk tuning
BATCH_GRID = [32, 64, 128]           # kandidat batch size untuk tuning (3 x 3 = 9 kombinasi)

CSV_HEADER = [
    "run_id", "epoch", "steps", "lr", "batch_size", "train_loss",
    "val_loss", "val_ppl", "waktu_detik",
]


# ---------------------------------------------------------------------------
# 1. Custom Cross Entropy Loss
# ---------------------------------------------------------------------------
def cross_entropy_kustom(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross entropy yang ditulis sendiri: rata-rata -log p(target) untuk semua posisi.

    Shape:
        logits  : (B, T, V) skor mentah dari model (belum softmax)
        targets : (B, T)    ID token benar (LongTensor)
    Output: skalar (rata-rata atas B*T posisi).

    Cara kerja:
        1. log-softmax stabil: log p = logits - logsumexp(logits)  -> (B, T, V).
           Mengurangi logsumexp mencegah overflow exp() pada logits besar.
        2. Ambil log p milik token target dengan gather -> (B, T, 1) -> (B, T).
        3. Negasikan (NLL) dan rata-ratakan.
    """
    if logits.dim() != 3:
        raise ValueError(f"logits harus (B, T, V), dapat {tuple(logits.shape)}")
    if targets.shape != logits.shape[:2]:
        raise ValueError(
            f"targets harus (B, T) = {tuple(logits.shape[:2])}, dapat {tuple(targets.shape)}"
        )
    log_p = logits - torch.logsumexp(logits, dim=-1, keepdim=True)   # (B, T, V)
    nll = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)       # (B, T)
    return nll.mean()


def perplexity(loss: float) -> float:
    """Perplexity = exp(loss). Loss dalam nats (ln), jadi PPL = exp(loss)."""
    return math.exp(loss)


# ---------------------------------------------------------------------------
# 2. Evaluasi (train & val loss, rata-rata eval_iters batch)
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model: GPT, split: str, eval_iters: int) -> float:
    """Rata-rata loss pada split 'train' atau 'val' dari eval_iters batch acak.

    model.eval() mematikan dropout agar loss evaluasi deterministik terhadap bobot.
    torch.no_grad() tidak menyimpan graph gradien, sehingga hemat memori.
    Mode train model dikembalikan di akhir.
    """
    mode_awal = model.training
    model.eval()
    total = 0.0
    for _ in range(eval_iters):
        x, y = get_batch(split)
        logits, _ = model(x)
        total += cross_entropy_kustom(logits, y).item()
    model.train(mode_awal)
    return total / eval_iters


# ---------------------------------------------------------------------------
# 3. Checkpoint & CSV & grafik
# ---------------------------------------------------------------------------
def simpan_checkpoint(path: Path, model: GPT, model_cfg: GPTConfig, train_cfg: TrainConfig,
                      vocab_path: Path, epoch: int, val_loss: float, run_id: str) -> None:
    """Menyimpan bobot + config + path vocab (kontrak arsitektur-model.md bagian 4)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "gpt_config": asdict(model_cfg),
        "train_config": {
            "batch_size": train_cfg.batch_size,
            "learning_rate": train_cfg.learning_rate,
            "seed": train_cfg.seed,
            "dataset_revision": train_cfg.dataset_revision,
            "num_articles": train_cfg.num_articles,
        },
        "vocab_path": str(vocab_path),
        "epoch": epoch,
        "val_loss": val_loss,
        "run_id": run_id,
    }
    torch.save(payload, path)


def muat_checkpoint(path: Path, device: str = "cpu") -> dict:
    """Memuat payload checkpoint yang dibuat simpan_checkpoint."""
    return torch.load(path, map_location=device, weights_only=False)


def tulis_csv_baris(path: Path, baris: dict) -> None:
    """Menambah satu baris ke CSV metrik; header ditulis otomatis jika file baru."""
    path.parent.mkdir(parents=True, exist_ok=True)
    baru = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if baru:
            writer.writeheader()
        writer.writerow({k: baris[k] for k in CSV_HEADER})


def simpan_grafik(history: list, png_path: Path, judul: str) -> None:
    """Grafik train/val loss dan val perplexity per epoch."""
    import matplotlib
    matplotlib.use("Agg")  # tanpa jendela GUI, aman di server/Colab
    import matplotlib.pyplot as plt

    epoch = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epoch, [h["train_loss"] for h in history], marker="o", label="train loss")
    ax1.plot(epoch, [h["val_loss"] for h in history], marker="o", label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross entropy (nats)")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epoch, [h["val_ppl"] for h in history], marker="o", color="tab:green")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("perplexity")
    ax2.set_title("Validation perplexity")
    ax2.grid(alpha=0.3)

    fig.suptitle(judul)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def run_id_berikutnya(folder: Path = RUNS_DIR) -> str:
    """Nomor run berikutnya berdasarkan file run-XXX_metrics.csv yang sudah ada."""
    folder.mkdir(parents=True, exist_ok=True)
    nomor = [
        int(p.name.split("_")[0].split("-")[1])
        for p in folder.glob("run-*_metrics.csv")
    ]
    return f"run-{(max(nomor) + 1) if nomor else 1:03d}"


# ---------------------------------------------------------------------------
# 4. Loop training berbasis epoch
# ---------------------------------------------------------------------------
def latih(model: GPT, optimizer: torch.optim.Optimizer, *, model_cfg: GPTConfig,
          train_cfg: TrainConfig, epochs: int, steps_per_epoch: int, eval_iters: int,
          grad_clip: float, run_id: str, metrics_csv: Path, ckpt_path: Path,
          vocab_path: Path, grafik_path: Path | None = None, judul: str = "",
          patience: int | None = None) -> list:
    """Melatih model selama `epochs` epoch dan mengembalikan riwayat per epoch.

    Satu epoch = steps_per_epoch iterasi (sekitar satu kali lewat seluruh token train,
    dihitung di main()). Setelah setiap epoch dihitung train loss dan val loss,
    val perplexity, lalu baris CSV ditulis. Checkpoint disimpan hanya bila val loss
    membaik (model terbaik).
    """
    device = train_cfg.device
    model.to(device).train()
    history = []
    best_val = float("inf")
    tanpa_perbaikan = 0
    mulai_total = time.time()

    for epoch in range(1, epochs + 1):
        mulai = time.time()
        jumlah_loss = 0.0
        for _ in range(steps_per_epoch):
            x, y = get_batch("train")                 # x, y: (B, T) LongTensor
            logits, _ = model(x)                       # logits: (B, T, V); loss dihitung sendiri
            loss = cross_entropy_kustom(logits, y)     # skalar
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss tidak finite di epoch {epoch}: {loss.item()}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Gradient clipping: batasi norm gradien global agar update tidak meledak.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            jumlah_loss += loss.item()

        train_loss = jumlah_loss / steps_per_epoch  # rata-rata loss batch selama epoch
        val_loss = estimate_loss(model, "val", eval_iters)
        val_ppl = perplexity(val_loss)
        lr_sekarang = optimizer.param_groups[0]["lr"]
        durasi = time.time() - mulai

        baris = {
            "run_id": run_id, "epoch": epoch, "steps": steps_per_epoch,
            "lr": lr_sekarang, "batch_size": train_cfg.batch_size,
            "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
            "val_ppl": round(val_ppl, 4), "waktu_detik": round(durasi, 1),
        }
        tulis_csv_baris(metrics_csv, baris)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_ppl": val_ppl})
        print(f"[{run_id}] epoch {epoch:3d}/{epochs} | train {train_loss:.4f} | "
              f"val {val_loss:.4f} | val ppl {val_ppl:.2f} | {durasi:.1f}s")

        # ModelCheckpoint: hanya menimpa ckpt_path bila val loss membaik.
        # Model yang lebih buruk tidak pernah menimpa checkpoint terbaik.
        if val_loss < best_val:
            best_val = val_loss
            tanpa_perbaikan = 0
            simpan_checkpoint(ckpt_path, model, model_cfg, train_cfg, vocab_path,
                              epoch, val_loss, run_id)
        else:
            tanpa_perbaikan += 1
            # Early stopping: berhenti bila val loss tidak membaik selama `patience` epoch.
            if patience is not None and tanpa_perbaikan >= patience:
                print(f"[{run_id}] early stopping di epoch {epoch}: val loss tidak membaik "
                      f"selama {patience} epoch (terbaik {best_val:.4f})")
                break

    if grafik_path is not None:
        simpan_grafik(history, grafik_path, judul or run_id)
    print(f"[{run_id}] selesai {time.time() - mulai_total:.1f}s, "
          f"val loss terbaik {best_val:.4f} (ppl {perplexity(best_val):.2f})")
    return history


# ---------------------------------------------------------------------------
# 5. Persiapan data & tuning
# ---------------------------------------------------------------------------
def ambil_teks(num_articles: int, revision: str) -> str:
    """Teks korpus dari Hugging Face, di-cache ke data/cache agar tidak diunduh ulang."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"corpus_{num_articles}_{revision[:8]}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    teks = load_text(num_articles=num_articles, revision=revision)
    cache.write_text(teks, encoding="utf-8")
    return teks


def siapkan_data(teks: str, train_cfg: TrainConfig, model_cfg: GPTConfig):
    """Memanggil prepare_data, lalu menghitung steps per epoch dan vocab model.

    steps_per_epoch = jumlah token train // (batch_size * block_size), minimal 1.
    Satu iterasi memakai B*T token, sehingga satu epoch kira-kira melihat seluruh token.
    """
    tokenizer = prepare_data(teks, train_cfg, model_cfg, val_fraction=0.1)
    model_cfg.vocab_size = tokenizer.vocab_size
    steps = max(1, data.train_data.numel() // (train_cfg.batch_size * model_cfg.block_size))
    return tokenizer, steps


def simpan_vocab(tokenizer: CharTokenizer, path: Path) -> Path:
    tokenizer.save(path)
    return path


def jumlah_baris_csv(path: Path) -> int:
    """Jumlah baris data (tanpa header) pada CSV metrik."""
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def baca_history_csv(path: Path) -> list:
    """Membaca riwayat epoch dari CSV metrik yang sudah ada."""
    with path.open(encoding="utf-8") as f:
        return [
            {"epoch": int(r["epoch"]), "train_loss": float(r["train_loss"]),
             "val_loss": float(r["val_loss"]), "val_ppl": float(r["val_ppl"])}
            for r in csv.DictReader(f)
        ]


def tuning(teks: str, base_model: GPTConfig, base_train: TrainConfig, epochs: int,
           eval_iters: int, grad_clip: float, out_dir: Path = TUNING_DIR) -> Path:
    """Grid search learning rate x batch size. Hasil ke out_dir/tuning_results.csv.

    Setiap kombinasi dilatih dari bobot awal yang sama (seed sama) selama `epochs`.
    Kombinasi dengan val perplexity terkecil dicatat sebagai terbaik.
    Checkpoint tuning dan vocab disimpan di dalam out_dir (tidak menyentuh ckpt.pt utama).
    """
    hasil_csv = out_dir / "tuning_results.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    ringkasan = []
    for bs in BATCH_GRID:
        for lr in LR_GRID:
            run_id = f"tune-bs{bs}-lr{lr:g}"
            train_cfg = TrainConfig(**{**asdict(base_train), "batch_size": bs,
                                       "learning_rate": lr})
            model_cfg = GPTConfig(**{**asdict(base_model)})
            metrics = out_dir / f"{run_id}_metrics.csv"
            if metrics.exists() and jumlah_baris_csv(metrics) >= epochs:
                # Kombinasi sudah selesai: pakai catatan CSV yang tersimpan, tidak diulang.
                history = baca_history_csv(metrics)
                print(f"[{run_id}] sudah selesai sebelumnya, memakai {metrics.name}")
            else:
                tokenizer, steps = siapkan_data(teks, train_cfg, model_cfg)
                vocab_path = simpan_vocab(tokenizer, out_dir / "vocab.json")
                torch.manual_seed(train_cfg.seed)
                model = GPT(model_cfg)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
                if metrics.exists():
                    metrics.unlink()  # catatan parsial dari run yang terpotong
                history = latih(
                    model, opt, model_cfg=model_cfg, train_cfg=train_cfg, epochs=epochs,
                    steps_per_epoch=steps, eval_iters=eval_iters, grad_clip=grad_clip,
                    run_id=run_id, metrics_csv=metrics,
                    ckpt_path=out_dir / "checkpoints" / f"{run_id}.pt",
                    vocab_path=vocab_path,
                )
            terbaik = min(history, key=lambda h: h["val_loss"])
            ringkasan.append({
                "run_id": run_id, "learning_rate": lr, "batch_size": bs,
                "epochs": epochs, "best_val_loss": round(terbaik["val_loss"], 6),
                "best_val_ppl": round(terbaik["val_ppl"], 4),
            })

    with hasil_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ringkasan[0].keys()))
        writer.writeheader()
        writer.writerows(ringkasan)
    terbaik = min(ringkasan, key=lambda r: r["best_val_ppl"])
    print(f"Tuning selesai. Terbaik: lr={terbaik['learning_rate']:g}, "
          f"batch={terbaik['batch_size']}, val ppl={terbaik['best_val_ppl']}")
    return hasil_csv


# ---------------------------------------------------------------------------
# 6. Entry point
# ---------------------------------------------------------------------------
def buat_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Training Mini-GPT")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-articles", type=int, default=5000)
    p.add_argument("--revision", type=str, default=REVISI_DATASET)
    p.add_argument("--eval-iters", type=int, default=100)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tune", action="store_true",
                   help="grid search lr x batch_size (memakai --epochs per kombinasi)")
    p.add_argument("--run-id", type=str, default=None,
                   help="kosong = otomatis run-XXX berikutnya")
    p.add_argument("--tune-dir", type=Path, default=TUNING_DIR,
                   help="folder keluaran tuning (CSV, metrik, checkpoint, vocab)")
    return p


def main(argv=None) -> None:
    args = buat_parser().parse_args(argv)
    train_cfg = TrainConfig(
        batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed,
        dataset_revision=args.revision, num_articles=args.num_articles,
    )
    model_cfg = GPTConfig()  # hyperparameter arsitektur baseline dari arsitektur-model.md
    torch.manual_seed(train_cfg.seed)

    teks = ambil_teks(train_cfg.num_articles, train_cfg.dataset_revision)

    if args.tune:
        tuning(teks, model_cfg, train_cfg, args.epochs, args.eval_iters, args.grad_clip,
               out_dir=args.tune_dir)
        return

    tokenizer, steps = siapkan_data(teks, train_cfg, model_cfg)
    vocab_path = simpan_vocab(tokenizer, CHECKPOINT_DIR / "vocab.json")
    model = GPT(model_cfg)
    print(f"parameter = {model.jumlah_parameter():,}, device = {train_cfg.device}, "
          f"vocab = {model_cfg.vocab_size}, steps/epoch = {steps}")

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=0.1)
    run_id = args.run_id or run_id_berikutnya()
    latih(
        model, opt, model_cfg=model_cfg, train_cfg=train_cfg, epochs=args.epochs,
        steps_per_epoch=steps, eval_iters=args.eval_iters, grad_clip=args.grad_clip,
        run_id=run_id,
        metrics_csv=RUNS_DIR / f"{run_id}_metrics.csv",
        ckpt_path=CHECKPOINT_DIR / "ckpt.pt",
        vocab_path=vocab_path,
        grafik_path=OUTPUTS / f"{run_id}_loss.png",
        judul=f"{run_id} | lr={train_cfg.learning_rate:g} batch={train_cfg.batch_size}",
    )


if __name__ == "__main__":
    main()

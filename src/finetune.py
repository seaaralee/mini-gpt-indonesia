"""Fine-tuning Mini-GPT (Anggota 3): melanjutkan training dari checkpoint yang sudah ada,
pada teks baru (mis. kumpulan artikel atau teks domain tertentu).

Jalankan dari root repo:
    python src/finetune.py --text-file data/domain.txt --epochs 3 --lr 1e-4
    python src/finetune.py                        # tanpa --text-file: pakai korpus wikipedia-id

Prinsip:
    - Bobot diambil dari outputs/checkpoints/ckpt.pt (hasil train.py).
    - Vocab WAJIB memakai tokenizer checkpoint. Jika tidak, ID token tidak lagi cocok
      dengan embedding yang sudah dilatih. Karena itu teks baru di-encode memakai
      CharTokenizer dari checkpoint; karakter yang tidak ada di vocab menjadi <unk>.
    - learning rate default lebih kecil (1e-4) agar bobot yang sudah baik tidak rusak.
    - Hasil disimpan di outputs/checkpoints/ft_ckpt.pt, sehingga ckpt.pt tidak tertimpa.
"""

import argparse
import sys
import os
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402
from config import GPTConfig, TrainConfig  # noqa: E402
from data import CharTokenizer, prepare_data  # noqa: E402
from model import GPT  # noqa: E402
from train import (  # noqa: E402
    CHECKPOINT_DIR, OUTPUTS, REVISI_DATASET, RUNS_DIR,
    ambil_teks, estimate_loss, latih, muat_checkpoint, perplexity,
)


def ft_run_id_berikutnya() -> str:
    """Nomor fine-tune berikutnya: ft-001, ft-002, ... berdasarkan file metrik yang ada."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    nomor = [
        int(p.name.split("_")[0].split("-")[1])
        for p in RUNS_DIR.glob("ft-*_metrics.csv")
    ]
    return f"ft-{(max(nomor) + 1) if nomor else 1:03d}"


def encode_dengan_vocab_checkpoint(teks: str, tokenizer: CharTokenizer, train_cfg: TrainConfig):
    """Membagi teks 90/10 seperti prepare_data, lalu encode memakai tokenizer checkpoint.

    Mengembalikan (train_ids, val_ids) sebagai LongTensor 1D.
    Pembagian memakai cara yang sama dengan prepare_data agar split konsisten.
    """
    train_chars = int(len(teks) * 0.9)
    train_chars = max(1, min(train_chars, len(teks) - 1))
    train_ids = torch.tensor(tokenizer.encode(teks[:train_chars]), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(teks[train_chars:]), dtype=torch.long)
    return train_ids, val_ids


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fine-tuning Mini-GPT dari checkpoint")
    p.add_argument("--ckpt", type=Path, default=CHECKPOINT_DIR / "ckpt.pt")
    p.add_argument("--text-file", type=Path, default=None,
                   help="file .txt untuk fine-tuning; kosong = korpus wikipedia-id")
    p.add_argument("--num-articles", type=int, default=5000)
    p.add_argument("--revision", type=str, default=REVISI_DATASET)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=None,
                   help="kosong = ikut batch_size dari checkpoint")
    p.add_argument("--eval-iters", type=int, default=100)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=None,
                   help="early stopping: berhenti bila val loss tidak membaik N epoch")
    p.add_argument("--run-id", type=str, default=None,
                   help="kosong = ft-XXX berikutnya")
    p.add_argument("--out-ckpt", type=Path, default=CHECKPOINT_DIR / "ft_ckpt.pt",
                   help="checkpoint terbaik run ini (tidak menimpa run lain)")
    args = p.parse_args(argv)

    # 1. Muat checkpoint: config model, bobot, dan vocab.
    payload = muat_checkpoint(args.ckpt)
    model_cfg = GPTConfig(**payload["gpt_config"])
    vocab_path = CHECKPOINT_DIR / "vocab.json"
    if not vocab_path.exists():  # path di checkpoint bisa tidak valid jika folder dipindah
        vocab_path = Path(payload["vocab_path"])
    tokenizer = CharTokenizer.load(vocab_path)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"vocab checkpoint ({tokenizer.vocab_size}) tidak sama dengan "
            f"vocab_size model ({model_cfg.vocab_size})"
        )

    batch = args.batch_size or payload["train_config"]["batch_size"]
    train_cfg = TrainConfig(batch_size=batch, learning_rate=args.lr, seed=args.seed,
                            dataset_revision=args.revision, num_articles=args.num_articles)
    torch.manual_seed(train_cfg.seed)

    model = GPT(model_cfg)
    model.load_state_dict(payload["model_state"])
    model.to(train_cfg.device)

    # 2. Data: prepare_data menyiapkan generator RNG, batch size, dan block size.
    #    Tokenizer yang dibangun prepare_data diganti dengan tokenizer checkpoint
    #    (lihat docstring modul). Tensor di modul data diatur langsung agar
    #    get_batch memakai ID yang benar.
    teks = (args.text_file.read_text(encoding="utf-8") if args.text_file
            else ambil_teks(train_cfg.num_articles, train_cfg.dataset_revision))
    prepare_data(teks, train_cfg, model_cfg, val_fraction=0.1)
    train_ids, val_ids = encode_dengan_vocab_checkpoint(teks, tokenizer, train_cfg)
    data.train_data, data.val_data, data._tokenizer = train_ids, val_ids, tokenizer

    unk = tokenizer.stoi[tokenizer.UNK]
    unk_rate = float((torch.cat([train_ids, val_ids]) == unk).float().mean())
    steps = max(1, train_ids.numel() // (batch * model_cfg.block_size))
    print(f"fine-tune: train {train_ids.numel():,} token, val {val_ids.numel():,} token, "
          f"proporsi <unk> {unk_rate:.4%}, steps/epoch = {steps}")

    # 3. Baseline sebelum fine-tune, untuk pembanding di grafik/CSV.
    val_awal = estimate_loss(model, "val", args.eval_iters)
    print(f"val loss sebelum fine-tune = {val_awal:.4f} (ppl {perplexity(val_awal):.2f})")

    # 4. Fine-tune dengan loop yang sama dengan train.py.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    run_id = args.run_id or ft_run_id_berikutnya()
    latih(
        model, opt, model_cfg=model_cfg, train_cfg=train_cfg, epochs=args.epochs,
        steps_per_epoch=steps, eval_iters=args.eval_iters, grad_clip=args.grad_clip,
        run_id=run_id,
        metrics_csv=RUNS_DIR / f"{run_id}_metrics.csv",
        ckpt_path=args.out_ckpt,
        vocab_path=vocab_path,
        grafik_path=OUTPUTS / f"{run_id}_loss.png",
        judul=f"{run_id} fine-tune | lr={args.lr:g} batch={batch}",
        patience=args.patience,
    )


if __name__ == "__main__":
    main()

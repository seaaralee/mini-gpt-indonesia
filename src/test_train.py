"""Uji train.py dan finetune.py (Anggota 3).

Jalankan dari root repo:
    python -m pytest src/test_train.py -v
"""

import csv
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402
import train  # noqa: E402
from config import GPTConfig, TrainConfig  # noqa: E402
from data import prepare_data  # noqa: E402
from model import GPT  # noqa: E402


def test_cross_entropy_kustom_sama_dengan_pytorch():
    """Hasil custom CE harus sama dengan F.cross_entropy (hanya dipakai sebagai pembanding)."""
    torch.manual_seed(0)
    logits = torch.randn(4, 9, 37)
    targets = torch.randint(0, 37, (4, 9))
    kustom = train.cross_entropy_kustom(logits, targets)
    referensi = F.cross_entropy(logits.reshape(-1, 37), targets.reshape(-1))
    assert torch.allclose(kustom, referensi, atol=1e-5)


def test_cross_entropy_kustom_stabil_untuk_logits_besar():
    """logsumexp mencegah overflow: logits ~1e4 tidak boleh menghasilkan inf/nan."""
    logits = torch.zeros(1, 2, 5)
    logits[0, 0, 3] = 1e4
    logits[0, 1, 1] = -1e4
    targets = torch.tensor([[3, 0]])
    hasil = train.cross_entropy_kustom(logits, targets)
    assert torch.isfinite(hasil)


def test_cross_entropy_kustom_tolak_shape_salah():
    with pytest.raises(ValueError):
        train.cross_entropy_kustom(torch.randn(2, 3), torch.zeros(2, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        train.cross_entropy_kustom(torch.randn(2, 3, 5), torch.zeros(2, 4, dtype=torch.long))


def test_perplexity_sama_dengan_exp_loss():
    assert math.isclose(train.perplexity(math.log(100)), 100.0, rel_tol=1e-9)


def test_tulis_csv_baris_header_sekali(tmp_path):
    path = tmp_path / "m.csv"
    baris = {k: 1 for k in train.CSV_HEADER}
    train.tulis_csv_baris(path, baris)
    train.tulis_csv_baris(path, baris)
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == train.CSV_HEADER
    assert len(rows) == 3  # header + 2 baris


def test_run_id_berikutnya(tmp_path):
    assert train.run_id_berikutnya(tmp_path) == "run-001"
    (tmp_path / "run-001_metrics.csv").write_text("x", encoding="utf-8")
    (tmp_path / "run-004_metrics.csv").write_text("x", encoding="utf-8")
    assert train.run_id_berikutnya(tmp_path) == "run-005"


def _model_kecil():
    cfg = GPTConfig(vocab_size=0, block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    return cfg


def _teks_dummy():
    return "Indonesia adalah negara kepulauan di Asia Tenggara. " * 60


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    cfg = _model_kecil()
    cfg.vocab_size = 20
    model = GPT(cfg)
    path = tmp_path / "ckpt.pt"
    train_cfg = TrainConfig(device="cpu", batch_size=4)
    train.simpan_checkpoint(path, model, cfg, train_cfg, tmp_path / "vocab.json",
                            epoch=2, val_loss=1.5, run_id="run-test")
    payload = train.muat_checkpoint(path)

    assert payload["gpt_config"] == asdict(cfg)
    assert payload["epoch"] == 2 and payload["run_id"] == "run-test"
    baru = GPT(GPTConfig(**payload["gpt_config"]))
    baru.load_state_dict(payload["model_state"])  # harus cocok persis
    for (na, pa), (nb, pb) in zip(model.state_dict().items(), baru.state_dict().items()):
        assert na == nb and torch.equal(pa, pb)


def test_latih_dummy_menulis_csv_checkpoint_dan_grafik(tmp_path):
    """Smoke test: model kecil, teks dummy, 2 epoch. Hanya memastikan pipeline berjalan."""
    cfg = _model_kecil()
    train_cfg = TrainConfig(batch_size=4, learning_rate=1e-3, seed=1, device="cpu")
    torch.manual_seed(train_cfg.seed)
    tokenizer = prepare_data(_teks_dummy(), train_cfg, cfg, val_fraction=0.1)
    cfg.vocab_size = tokenizer.vocab_size
    steps = max(1, data.train_data.numel() // (train_cfg.batch_size * cfg.block_size))
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate)

    csv_path = tmp_path / "run-test_metrics.csv"
    ckpt = tmp_path / "ckpt.pt"
    png = tmp_path / "run-test_loss.png"
    history = train.latih(
        model, opt, model_cfg=cfg, train_cfg=train_cfg, epochs=2, steps_per_epoch=steps,
        eval_iters=3, grad_clip=1.0, run_id="run-test", metrics_csv=csv_path,
        ckpt_path=ckpt, vocab_path=tmp_path / "vocab.json", grafik_path=png, judul="uji",
    )

    assert len(history) == 2
    assert all(math.isfinite(h["val_loss"]) for h in history)
    assert csv_path.exists() and ckpt.exists() and png.stat().st_size > 0
    with csv_path.open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2


def test_finetune_memakai_vocab_checkpoint(tmp_path, monkeypatch):
    """finetune harus memakai vocab checkpoint: karakter baru jadi <unk>, bukan ID baru."""
    import finetune

    # Buat checkpoint dasar dengan vocab kecil lewat jalur train.py.
    cfg = _model_kecil()
    train_cfg = TrainConfig(batch_size=4, seed=1, device="cpu")
    tokenizer = prepare_data(_teks_dummy(), train_cfg, cfg, val_fraction=0.1)
    cfg.vocab_size = tokenizer.vocab_size
    vocab_path = tmp_path / "vocab.json"
    tokenizer.save(vocab_path)
    model = GPT(cfg)
    ckpt = tmp_path / "ckpt.pt"
    train.simpan_checkpoint(ckpt, model, cfg, train_cfg, vocab_path,
                            epoch=1, val_loss=1.0, run_id="run-base")

    # Redirect semua folder keluaran ke tmp_path agar tidak menyentuh outputs/ asli.
    monkeypatch.setattr(finetune, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(finetune, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(finetune, "OUTPUTS", tmp_path)
    monkeypatch.setattr(train, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train, "OUTPUTS", tmp_path)

    teks_baru = "Indonesia adalah negara kepulauan. ZZZZZZZZZZ " * 60
    teks_file = tmp_path / "baru.txt"
    teks_file.write_text(teks_baru, encoding="utf-8")

    finetune.main([
        "--ckpt", str(ckpt), "--text-file", str(teks_file),
        "--epochs", "1", "--lr", "1e-4", "--batch-size", "4", "--eval-iters", "2",
    ])

    assert (tmp_path / "ft_ckpt.pt").exists()
    assert (tmp_path / "runs" / "ft-001_metrics.csv").exists()
    # Z tidak ada di vocab checkpoint, jadi tidak boleh lolos sebagai ID valid.
    assert "Z" not in tokenizer.stoi
    assert torch.all(data.train_data < tokenizer.vocab_size)
    assert torch.all(data.val_data < tokenizer.vocab_size)

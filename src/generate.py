"""Generate teks dari checkpoint Mini-GPT (kontrak arsitektur-model.md bagian 4).

Memuat checkpoint + vocab, lalu menambah teks dari prompt yang diberikan.

Jalankan dari root repo:
    python src/generate.py --prompt "Indonesia adalah" --prompt "Jakarta merupakan"
    python src/generate.py --ckpt outputs/checkpoints/ft_ckpt.pt --max-new-tokens 300
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import GPTConfig  # noqa: E402
from data import CharTokenizer  # noqa: E402
from model import GPT  # noqa: E402
from train import CHECKPOINT_DIR, muat_checkpoint  # noqa: E402


def muat_model(ckpt_path: Path, device: str = "cpu"):
    """Mengembalikan (model, tokenizer) dari checkpoint dan vocab-nya."""
    payload = muat_checkpoint(ckpt_path, device)
    cfg = GPTConfig(**payload["gpt_config"])
    # Vocab yang dipakai adalah vocab yang disimpan bersama checkpoint itu sendiri,
    # supaya ID token selalu cocok dengan embedding model (penting untuk tuning_5ep/).
    vocab_path = Path(payload["vocab_path"])
    if not vocab_path.exists():  # path tidak valid jika folder dipindah: pakai default
        vocab_path = CHECKPOINT_DIR / "vocab.json"
    tokenizer = CharTokenizer.load(vocab_path)
    model = GPT(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, tokenizer


def generate_teks(model: GPT, tokenizer: CharTokenizer, prompt: str, *,
                  max_new_tokens: int, temperature: float, top_k: int, seed: int,
                  device: str = "cpu") -> str:
    """Men-sampling teks lanjutan dari prompt. Seed dikunci agar hasil bisa diulang."""
    torch.manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens,
                         temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


def mode_interaktif(model: GPT, tokenizer: CharTokenizer, args) -> None:
    """Loop terminal: ketik prompt, model melanjutkan teksnya. 'keluar' untuk berhenti."""
    print("Mini-GPT siap. Ketik prompt lalu Enter. Ketik 'keluar' untuk berhenti.")
    while True:
        try:
            prompt = input("\nPrompt> ").strip().lstrip("﻿")  # BOM dari pipe/Windows
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() in ("keluar", "exit", "quit"):
            break
        if not prompt:
            continue
        teks = generate_teks(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_k=args.top_k, seed=args.seed)
        print(f"Model > {teks}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Generate teks Mini-GPT")
    p.add_argument("--ckpt", type=Path, default=CHECKPOINT_DIR / "best_ckpt.pt",
                   help="default: checkpoint final (best_ckpt.pt)")
    p.add_argument("--prompt", action="append", default=None,
                   help="bisa dipakai beberapa kali; tanpa --prompt = mode interaktif")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", type=Path, default=None, help="simpan hasil ke file .txt")
    args = p.parse_args(argv)

    model, tokenizer = muat_model(args.ckpt)
    if not args.prompt:
        mode_interaktif(model, tokenizer, args)
        return
    prompts = args.prompt
    hasil = []
    for prompt in prompts:
        teks = generate_teks(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_k=args.top_k, seed=args.seed)
        hasil.append(f"PROMPT: {prompt}\nOUTPUT: {teks}\n")
    keluaran = "\n---\n".join(hasil)
    print(keluaran)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(keluaran, encoding="utf-8")


if __name__ == "__main__":
    main()

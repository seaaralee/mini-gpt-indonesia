"""Pemrosesan data untuk proyek Mini-GPT Bahasa Indonesia."""


def load_text(num_articles: int, revision: str) -> str:
    """Memuat N artikel pertama dan menggabungkan kolom ``text`` menjadi satu string."""
    if not isinstance(num_articles, int) or isinstance(num_articles, bool):
        raise TypeError("num_articles harus bertipe integer")
    if num_articles <= 0:
        raise ValueError("num_articles harus lebih besar dari 0")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision harus berupa commit hash yang tidak kosong")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Package 'datasets' belum terpasang. Jalankan: pip install datasets"
        ) from exc

    dataset = load_dataset(
        "indonesian-nlp/wikipedia-id",
        split="train",
        revision=revision,
        streaming=True,
    )

    artikel = []
    for nomor, row in enumerate(dataset, start=1):
        if nomor > num_articles:
            break

        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue

        baris_rapi = []
        for baris in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            baris = " ".join(baris.split())
            if baris:
                baris_rapi.append(baris)

        if baris_rapi:
            artikel.append("\n".join(baris_rapi))

    if not artikel:
        raise ValueError("Tidak ada artikel teks yang dapat diproses")

    return "\n\n".join(artikel)

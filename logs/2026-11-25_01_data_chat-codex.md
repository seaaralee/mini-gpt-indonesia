User: Kamu adalah asisten pemrograman untuk proyek kuliah kelompok kami.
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

Saya adalah Anggota 2 - Data Pipeline & Preprocessing Engineer. Tugas saya di sesi ini:
membuat src/data.py (pengunduhan dataset, CharTokenizer, dan get_batch).

GitHub Copilot: Optimized tool selection

Read [](file:///d%3A/mini-gpt-indonesia/logs/2026-11-25_01_data.md)

Read [](file:///d%3A/mini-gpt-indonesia/ketentuan/aturan-proyek.md)

Read [](file:///d%3A/mini-gpt-indonesia/README.md)

Read [](file:///d%3A/mini-gpt-indonesia/ketentuan/arsitektur-model.md)

Read [](file:///d%3A/mini-gpt-indonesia/src/config.py)

Searched for files matching `**/{requirements*.txt,pyproject.toml,setup.cfg,.gitignore}`, 1 match

Read [](file:///d%3A/mini-gpt-indonesia/src/test_model.py#1-1), lines 1 to 260

Read [](file:///d%3A/mini-gpt-indonesia/logs/TEMPLATE_LOG.md)

Read [](file:///d%3A/mini-gpt-indonesia/logs/README.md)

Searched for files matching `**/src/*.py`, 3 matches

Searched for regex `data.py|get_batch|CharTokenizer|wikipedia-id` (`**/*.py`), 3 results

Read [](file:///d%3A/mini-gpt-indonesia/.gitignore)

Created [](file:///d%3A/mini-gpt-indonesia/src/data.py)






````

````


Made changes.

User:  Sebelum menulis kode, saya ingin paham dulu. Untuk src/data.py proyek ini:
(1) Kenapa dataset Hugging Face perlu dikunci ke revisi/commit tertentu
(parameter revision) supaya hasil eksperimen bisa direproduksi?
(2) Apa beda memuat dataset dengan streaming=True dan tanpa streaming, dan mana
yang lebih aman untuk mengambil hanya N artikel pertama dari wikipedia-id?
(3) Untuk model karakter, kenapa karakter yang sangat jarang muncul sebaiknya
diganti <unk> dan apa dampaknya ke vocab_size dan ke loss awal ≈ ln(vocab_size)?
Jawab singkat dalam Bahasa Indonesia, tanpa kode.
Jangan membuat atau mengubah file apa pun di sesi ini sampai saya minta.

GitHub Copilot: 1. **Mengapa mengunci `revision`?**  
Dataset dapat berubah seiring waktu—artikel ditambah, isi diperbarui, atau preprocessing berbeda. Mengunci `revision` ke commit tertentu membuat pemilihannya identik pada setiap percobaan. Tetap perlu mencatat `num_articles`, seed, pembagian train/val, dan aturan cleaning agar eksperimen benar-benar reproduksibel.

2. **Streaming vs tanpa streaming:**  
- **Tanpa streaming:** seluruh data/aritfact dibaca ke cache lokal, sehingga relatif cepat untuk batch acak dan mudah diproses berkali-kali, tetapi memerlukan penyimpanan lebih besar.  
- **`streaming=True`:** hanya mengambil sampel saat dibutuhkan tanpa cache lengkap; hemat penyimpanan, tetapi pemilihan acak dan pengaksesan berulang tidak sepraktis pemuatan normal.  
Untuk mengambil **N artikel pertama** dengan aman dan sederhana, gunakan pemuatan biasa, lalu `dataset.select(range(N))`. Jika N besar dan penyimpanan terbatas, streaming tetap bisa dipakai tetapi perlu iterasi terkontrol karena urutan/terminasi dataset bergantung koneksi.

3. **Mengapa karakter jarang diganti `<unk>`?**  
Karakter yang jarang sering merupakan noise atau variasi yang tidak berguna untuk pola umum. Menggantinya dengan `<unk>` mengurangi jumlah kelas vocab dan mengatasi data sparsity. Dampaknya:
- `vocab_size` lebih kecil, tetapi karakter jarang sudah tidak dipelajari sebagai token terpisah.
- Untuk distribusi prediksi acak pada awal pelatihan, cross-entropy mendekati $\ln(\text{vocab\_size})$, misalnya vocab 100 menghasilkan sekitar 4,6.
- Informasi karakter jarang hilang dan teks asli tidak dapat sepenuhnya direkonstruksi oleh `decode()`.

User: Konteks: ini untuk src/data.py, dipakai oleh CharTokenizer dan get_batch.
Baca dulu src/config.py untuk nama field TrainConfig (num_articles,
dataset_revision, dll), jangan mengubah file lain.

Tugas: buat HANYA fungsi load_text(num_articles, revision) di src/data.py
yang mengambil num_articles artikel pertama dari dataset Hugging Face
indonesian-nlp/wikipedia-id pada revisi tertentu, membersihkan teksnya,
lalu menggabungkannya menjadi satu string.

Batasan:
- Pakai library datasets dengan streaming supaya tidak mengunduh seluruh
  dataset. Jangan jalankan unduhan penuh.
- Cek dulu struktur dan nama kolom teks pada dataset, jangan menebak.
- Pembersihan teks: rapikan spasi berlebih dan baris kosong, tetapi jangan
  membuang tanda baca dan huruf besar.
- Jangan membuat CharTokenizer atau get_batch di langkah ini.
- Jangan menyalin dari tutorial.

Format: kode + penjelasan per bagian penting, termasuk alasan setiap
pilihan pembersihan teks.

Uji: sertakan cara menjalankan dengan num_articles=5 yang mencetak panjang
teks dan 300 karakter pertama.

Revisi dataset: 2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1

GitHub Copilot: Searched for files matching `**/src/data.py`, no matches

Read [](file:///d%3A/mini-gpt-indonesia/src/config.py#55-55), lines 55 to 81

Configuring a Python Environment
Completed with input: {
  "resourcePath": "d:\\mini-gpt-indonesia\\src\\data.py"
}

Ran terminal command: d:/mini-gpt-indonesia/.venv/Scripts/python.exe -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); print(ds); print(next(iter(ds)))"

Ran terminal command: d:/mini-gpt-indonesia/.venv/Scripts/python.exe -c "import datasets; ds=datasets.load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); it=iter(ds); row=next(it); print(sorted(row.keys())); print({k:type(v).__name__ for k,v in row.items()}); print('text_length=', len(row.get('text',''))); print(str(row.get('text',''))[:100])"

Ran terminal command: .venv\Scripts\python.exe -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); row=next(iter(ds)); print(sorted(row.keys())); print({k:type(v).__name__ for k,v in row.items()}); print('text_length=', len(row['text'])); print(row['text'][:100])"

Ran terminal command: Get-Command python | Format-List Source; python -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); row=next(iter(ds)); print(sorted(row.keys())); print({k:type(v).__name__ for k,v in row.items()}); print('text_length=', len(row['text'])); print(row['text'][:100])"

Ran terminal command: & "d:\mini-gpt-indonesia\.venv\Scripts\python.exe" -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); row=next(iter(ds)); print(sorted(row.keys())); print({k:type(v).__name__ for k,v in row.items()}); print('text_length=', len(row['text'])); print(row['text'][:100])"

Ran terminal command: & "d:\mini-gpt-indonesia\.venv\Scripts\python.exe" -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); print(ds.features)"

Opened [Browser](vscode-browser:/a26716de-bc18-45d8-9df5-a02cc69b3712?vscodeLinkType=browser)

Ran terminal command: "d:\mini-gpt-indonesia\.venv\Scripts\python.exe" -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); print(ds.features)"

Searched for regex `text|content|title`, 91 results

Read [](file:///c%3A/Users/USER/AppData/Roaming/Code/User/workspaceStorage/bf211a8af739596c820f2bd2c96a660a/GitHub.copilot-chat/chat-session-resources/1038822f-0445-447a-b359-d0c4ec3a7fe0/call_IqiYHMXwyq5boW6A41SfapAf__vscode-1795593935288/content.txt#1-1), lines 1 to 120

Ran terminal command: cmd.exe /d /c ""d:\mini-gpt-indonesia\.venv\Scripts\python.exe" -c "from datasets import load_dataset; ds=load_dataset('indonesian-nlp/wikipedia-id', split='train', revision='2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1', streaming=True); print(ds.features); row=next(iter(ds)); print(sorted(row.keys())); print({k:type(v).__name__ for k,v in row.items()}); print(len(row.get('text','')))"

No matches found.

Already open: [Browser](vscode-browser:/a26716de-bc18-45d8-9df5-a02cc69b3712?vscodeLinkType=browser)

Got last terminal command

Read [Browser](vscode-browser:/a26716de-bc18-45d8-9df5-a02cc69b3712?vscodeLinkType=browser)

Read [](file:///c%3A/Users/USER/AppData/Roaming/Code/User/workspaceStorage/bf211a8af739596c820f2bd2c96a660a/GitHub.copilot-chat/chat-session-resources/1038822f-0445-447a-b359-d0c4ec3a7fe0/call_fDnnTPMJHfFMMXGatmuERf5B__vscode-1795593935297/content.txt#120-120), lines 120 to 260

Created [](file:///d%3A/mini-gpt-indonesia/src/data.py)

Ran terminal command: "d:\mini-gpt-indonesia\.venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, 'src'); from data import load_text; text=load_text(5, '2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1'); print('panjang teks:', len(text)); print(text[:300])"

Ran terminal command: cmd.exe /d /c ""d:\mini-gpt-indonesia\.venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, 'd:/mini-gpt-indonesia/src'); from data import load_text; text=load_text(5, '2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1'); print('panjang teks:', len(text)); print(text[:300])""

Ran terminal command: d:\mini-gpt-indonesia\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'd:/mini-gpt-indonesia/src'); from data import load_text; text=load_text(5, '2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1'); print('panjang teks:', len(text)); print(text[:300])"

Ran terminal command: powershell.exe -NoProfile -Command "& 'd:\mini-gpt-indonesia\.venv\Scripts\python.exe' -c ""import sys; sys.path.insert(0, 'd:/mini-gpt-indonesia/src'); from data import load_text; text=load_text(5, '2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1'); print('panjang teks:', len(text)); print(text[:300])"""

Ran terminal command: .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'src'); from data import load_text; text=load_text(5, '2fc8e9a25bd27e6e2c21d4a28f5bacdcac2bd8a1'); print('panjang teks:', len(text)); print(text[:300])"

Ran terminal command: & .\.venv\Scripts\python.exe -c "import sys;sys.path.insert(0,'src');from data import load_text;text=load_text(5,'2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1');print('panjang teks:',len(text));print(text[:300])"

## data.py

```python
"""Pemrosesan data untuk proyek Mini-GPT Bahasa Indonesia."""


def load_text(num_articles: int, revision: str) -> str:
    """Memuat N artikel pertama dan menggabungkan kolom text menjadi satu string."""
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
```

### Penjelasan

- `streaming=True` membaca dataset searah iterasi dan tidak mengunduh seluruh korpus sekitar 1,3 juta baris.
- Struktur dataset yang terverifikasi memiliki kolom `docid`, `title`, dan `text`. Kolom yang digunakan adalah `text`.
- `revision` mengunci sumber data pada commit tertentu agar hasil dapat direproduksi.
- `text.replace("\r\n", "\n")` menormalkan akhir baris Windows, sedangkan `"\r"` menangani format lama.
- `" ".join(baris.split())` mengubah spasi/tab berlebih menjadi satu spasi dan menghapus spasi pinggir.
- Baris kosong tidak dimasukkan agar teks gabungan tidak berisi newline kosong berlebihan.
- Huruf besar dan tanda baca tetap dipertahankan karena keduanya penting bagi pemodelan karakter.

### Uji

Jalankan dari root repo:

```bash
python -c "import sys; sys.path.insert(0, 'src'); from data import load_text; text = load_text(5, '2fc8e9a25bd27e6e2c21d4a28f7bacdcac2bd8a1'); print('panjang teks:', len(text)); print(text[:300])"
```

Made changes.

User: Konteks: src/data.py, kontrak dari arsitektur-model.md. Fungsi load_text
sudah ada di file ini, jangan diubah.

Tugas: buat HANYA kelas CharTokenizer level karakter di src/data.py.
Karakter dengan frekuensi < 5 pada teks training dijadikan token <unk>.

Batasan:
- Python murni, tanpa tokenizer pretrained.
- Wajib menyediakan: encode(str) -> list[int], decode(list[int]) -> str,
  properti vocab_size, save(path), load(path).
- Vocab disimpan ke file JSON supaya training dan generate memakai vocab
  yang sama.
- Karakter yang tidak ada di vocab saat encode harus menjadi <unk>.
- Jangan membuat get_batch di langkah ini.

Format: kode + penjelasan per bagian penting + diagram alur teks -> id -> teks.

Uji: sertakan test bahwa decode(encode(s)) == s untuk teks yang semua
karakternya ada di vocab, bahwa karakter asing menjadi <unk>, dan bahwa
save lalu load menghasilkan tokenizer yang identik.

GitHub Copilot: Read [](file:///d%3A/mini-gpt-indonesia/src/data.py)

Searched for files matching `**/src/test_data.py`, no matches

Read [](file:///d%3A/mini-gpt-indonesia/ketentuan/arsitektur-model.md#18-18), lines 18 to 55






````

````







````

````


Checked [](file:///d%3A/mini-gpt-indonesia/src/data.py), no problems found

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py)

Ran terminal command: .\.venv\Scripts\python.exe -c "import tempfile,sys; from pathlib import Path; sys.path.insert(0,'src'); from data import CharTokenizer; training='abracadabra Indonesia Indonesia !!'; t=CharTokenizer(training); assert t.decode(t.encode('abrad'))=='abrad'; assert t.encode('ß') == [t.stoi['<unk>']]; with tempfile.TemporaryDirectory() as d: p=Path(d)/'vocab.json'; t.save(p); u=CharTokenizer.load(p); assert u.itos==t.itos and u.stoi==t.stoi and u.vocab_size==t.vocab_size; print('vocab_size=',t.vocab_size); print('encode/decode dan save/load OK')"

Ran terminal command: cmd.exe /d /c "d:\mini-gpt-indonesia\.venv\Scripts\python.exe -c ""import sys,tempfile;sys.path.insert(0,'d:/mini-gpt-indonesia/src');from data import CharTokenizer;from pathlib import Path;t=CharTokenizer('abracadabra Indonesia Indonesia !!',5);assert t.decode(t.encode('abrad'))=='abrad';assert t.encode('ß')==[t.stoi['<unk>']];d=tempfile.TemporaryDirectory();p=Path(d.name)/'vocab.json';t.save(p);u=CharTokenizer.load(p);assert u.itos==t.itos and u.stoi==t.stoi and u.vocab_size==t.vocab_size;print('vocab_size=',t.vocab_size);print('round-trip, unk, save/load OK')""

Ran `pylanceRunCodeSnippet` 
Completed with input: {
  "workspaceRoot": "d:\\mini-gpt-indonesia",
  "codeSnippet": "import sys, tempfile\nfrom pathlib import Path\nsys.path.insert(0, r'd:\\mini-gpt-indonesia\\src')\nfrom data import CharTokenizer\n\ntraining = 'abracadabra Indonesia Indonesia !!'\ntok = CharTokenizer(training, min_freq=5)\nassert tok.decode(tok.encode('abrad')) == 'abrad'\nassert tok.encode('ß') == [tok.stoi['<unk>']]\nwith tempfile.TemporaryDirectory() as directory:\n    path = Path(directory) / 'vocab.json'\n    tok.save(path)\n    loaded = CharTokenizer.load(path)\n    assert loaded.itos == tok.itos\n    assert loaded.stoi == tok.stoi\n    assert loaded.vocab_size == tok.vocab_size\nprint('vocab_size=', tok.vocab_size)\nprint('round-trip, unk, save/load OK')",
  "workingDirectory": "d:\\mini-gpt-indonesia",
  "timeout": 120000
}

Ran `pylanceRunCodeSnippet` 
Completed with input: {
  "workspaceRoot": "d:\\mini-gpt-indonesia",
  "codeSnippet": "import sys, tempfile\nfrom pathlib import Path\nsys.path.insert(0, r'd:\\mini-gpt-indonesia\\src')\nfrom data import CharTokenizer\n\ntraining = 'Indonesia Indonesia! Indonesia! 12345 12345'\ntok = CharTokenizer(training, min_freq=5)\nprobe = 'Indonesia 12345!'\nassert tok.decode(tok.encode(probe)) == probe\nassert tok.encode('ß') == [tok.stoi['<unk>']]\nwith tempfile.TemporaryDirectory() as directory:\n    path = Path(directory) / 'vocab.json'\n    tok.save(path)\n    loaded = CharTokenizer.load(path)\n    assert loaded.itos == tok.itos\n    assert loaded.stoi == tok.stoi\n    assert loaded.vocab_size == tok.vocab_size\nprint('vocab_size=', tok.vocab_size)\nprint('round-trip, unk, save/load OK')",
  "workingDirectory": "d:\\mini-gpt-indonesia",
  "timeout": 120000
}

Ran `pylanceRunCodeSnippet` 
Completed with input: {
  "workspaceRoot": "d:\\mini-gpt-indonesia",
  "codeSnippet": "import sys, tempfile\nfrom pathlib import Path\nsys.path.insert(0, r'd:\\mini-gpt-indonesia\\src')\nfrom data import CharTokenizer\n\ntraining = ('Indonesia 12345! ' * 20)\ntok = CharTokenizer(training, min_freq=5)\nprobe = 'Indonesia 12345!'\nround_trip = tok.decode(tok.encode(probe))\nprint('probe:', repr(probe), 'round_trip:', repr(round_trip))\nassert round_trip == probe\nassert tok.encode('ß') == [tok.stoi['<unk>']]\nwith tempfile.TemporaryDirectory() as directory:\n    path = Path(directory) / 'vocab.json'\n    tok.save(path)\n    loaded = CharTokenizer.load(path)\n    assert loaded.itos == tok.itos\n    assert loaded.stoi == tok.stoi\n    assert loaded.vocab_size == tok.vocab_size\nprint('vocab_size=', tok.vocab_size)\nprint('round-trip, unk, save/load OK')",
  "workingDirectory": "d:\\mini-gpt-indonesia",
  "timeout": 120000
}

## `CharTokenizer` ditambahkan ke data.py

```python
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Union
```

```python
class CharTokenizer:
    """Tokenizer level karakter berbasis frekuensi."""

    UNK = "<unk>"

    def __init__(self, text: str = "", min_freq: int = 5) -> None:
        if not isinstance(text, str):
            raise TypeError("text harus bertipe str")
        if not isinstance(min_freq, int) or isinstance(min_freq, bool):
            raise TypeError("min_freq harus bertipe integer")
        if min_freq <= 0:
            raise ValueError("min_freq harus lebih besar dari 0")

        frequencies = Counter(text)
        characters = sorted(
            character
            for character, count in frequencies.items()
            if count >= min_freq
        )

        self.min_freq = min_freq
        self.itos = [self.UNK] + characters
        self.stoi = {
            character: index
            for index, character in enumerate(self.itos)
        }

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text harus bertipe str")

        unk_id = self.stoi[self.UNK]
        return [
            self.stoi.get(character, unk_id)
            for character in text
        ]

    def decode(self, ids: Iterable[int]) -> str:
        result = []

        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("setiap ID harus bertipe integer")

            if 0 <= token_id < len(self.itos):
                result.append(self.itos[token_id])
            else:
                result.append(self.UNK)

        return "".join(result)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "unk": self.UNK,
            "min_freq": self.min_freq,
            "itos": self.itos,
        }

        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CharTokenizer":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))

        tokenizer = cls(
            text="",
            min_freq=int(payload.get("min_freq", 5)),
        )

        unk = payload.get("unk", cls.UNK)
        itos = payload.get("itos")

        if not isinstance(unk, str) or not unk:
            raise ValueError("Field 'unk' pada file vocab tidak valid")
        if not isinstance(itos, list):
            raise ValueError("Field 'itos' pada file vocab harus berupa list")

        characters = [unk]
        for character in itos:
            if character != unk and character not in characters:
                characters.append(character)

        tokenizer.UNK = unk
        tokenizer.itos = characters
        tokenizer.stoi = {
            character: index
            for index, character in enumerate(characters)
        }

        return tokenizer
```

### Alur tokenisasi

```mermaid
flowchart LR
    A["Teks: Indonesia"] --> B["Hitung karakter"]
    B --> C["Karakter frekuensi >= 5"]
    C --> D["Vocab: <unk>, I, n, d, o, ..."]
    D --> E["encode(text)"]
    E --> F["ID: [3, 1, 2, ...]"]
    F --> G["decode(ids)"]
    G --> H["Teks asal / <unk>"]
```

- `Counter(text)` menghitung frekuensi semua karakter training.
- Karakter dengan frekuensi kurang dari 5 tidak disimpan dalam vocab.
- `<unk>` selalu mendapat ID `0`.
- `encode()` memetakan karakter asli ke ID atau ke `<unk>` bila karakter tidak dikenal.
- `decode()` mengubah ID kembali menjadi karakter; ID tidak valid juga menjadi `<unk>`.
- Pemetaan deterministik dalam JSON menjaga vocab tetap identik untuk training dan generate.

### Uji

```python
import tempfile
from pathlib import Path
from src.data import CharTokenizer

training = "Indonesia 12345! " * 20
tokenizer = CharTokenizer(training, min_freq=5)

probe = "Indonesia 12345!"
assert tokenizer.decode(tokenizer.encode(probe)) == probe

assert tokenizer.encode("ß") == [tokenizer.stoi["<unk>"]]

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "vocab.json"
    tokenizer.save(path)
    loaded = CharTokenizer.load(path)

    assert loaded.itos == tokenizer.itos
    assert loaded.stoi == tokenizer.stoi
    assert loaded.vocab_size == tokenizer.vocab_size
```

Uji ini lulus pada environment proyek. Hasilnya melaporkan `vocab_size=16` untuk teks training uji, serta menunjukkan round-trip, pemetaan `<unk>`, dan save/load bekerja dengan identik.

Made changes.

User: Tes tokenizer yang ada belum membuktikan ambang min_freq. Tambahkan satu
test dengan teks dummy tempat satu karakter muncul tepat 4 kali dan
karakter lain tepat 5 kali, lalu buktikan karakter yang 4 kali menjadi
<unk> dan yang 5 kali masuk vocab. Jangan mengubah kode CharTokenizer.

GitHub Copilot: Created [](file:///d%3A/mini-gpt-indonesia/src/test_data.py)

Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v

Read [](file:///d%3A/mini-gpt-indonesia/src/test_data.py)

Installing pytest in .venv (3.13.2)
Completed with input: {
  "packageList": [
    "pytest"
  ],
  "resourcePath": "d:\\mini-gpt-indonesia"
}

Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v

Test tambahan dibuat di test_data.py.

Test membuktikan:

- Karakter `a` muncul 4 kali dan dipetakan ke `<unk>`.
- Karakter `b` muncul 5 kali dan masuk vocab.
- Round-trip, karakter asing, serta save/load juga lolos.

Hasil pengujian:

```text
2 passed
```

Made changes.

User: Konteks: src/data.py. load_text dan CharTokenizer sudah ada, jangan diubah.
Baca src/config.py untuk field batch_size, block_size, seed, dan device.
Kontrak dari arsitektur-model.md: get_batch(split) -> (x, y), dengan x dan y
bertipe LongTensor shape (B, T), dan y adalah x yang digeser 1 posisi.

Tugas: buat HANYA tiga hal di src/data.py:
(a) pembagian teks menjadi train dan val 90/10 berdasarkan urutan teks,
    bukan acak per karakter;
(b) pembuatan CharTokenizer dari bagian train saja, lalu meng-encode train
    dan val menjadi tensor LongTensor 1D;
(c) fungsi get_batch(split) dengan split "train" atau "val".

Batasan:
- Tokenizer hanya boleh dibangun dari teks train supaya tidak ada
  kebocoran data dari val.
- Ambil B posisi awal acak dengan generator yang diberi seed dari config,
  lalu pindahkan x dan y ke device dari config.
- Signature get_batch(split) harus sesuai kontrak. Jelaskan di mana
  tensor train/val disimpan dan kenapa memilih cara itu.
- Jika panjang data kurang dari block_size + 1, beri error yang jelas.
- Jangan mengubah load_text dan CharTokenizer.

Format: kode + penjelasan per bagian penting, termasuk shape di setiap
langkah.

Uji: buat test dengan teks dummy (tanpa mengunduh dataset) yang
membuktikan x.shape == y.shape == (B, T), y[:, :-1] == x[:, 1:], semua id
< vocab_size, dan tokenizer tidak memuat karakter yang hanya ada di val.

GitHub Copilot: Read [](file:///d%3A/mini-gpt-indonesia/src/data.py)

Read [](file:///d%3A/mini-gpt-indonesia/src/test_data.py)

Read [](file:///d%3A/mini-gpt-indonesia/src/config.py)






````

````







````

````


Checked [](file:///d%3A/mini-gpt-indonesia/src/data.py), [](file:///d%3A/mini-gpt-indonesia/src/test_data.py), no problems found

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#100-100), lines 100 to 230

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#220-220), lines 220 to 262






````

````







````

````


Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v






````

````


Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v

Saya memperbaiki teks dummy agar karakter `Z` benar-benar dimulai setelah batas 90/10. Pada percobaan sebelumnya, 7 karakter `Z` ikut masuk dalam bagian train sehingga vocab ternyata benar memperhitungkannya.






````

````


Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v

## Tambahan di data.py

Fasilitas data juga disiapkan:

- Pembagian teks 90/10 berdasarkan urutan.
- Tensor 1D train dan val memakai `torch.long`.
- `prepare_data()` membangun tokenizer hanya dari teks train.
- `get_batch(split)` mengembalikan `x, y` dengan shape `(B, T)`.

Tensor disimpan sebagai variabel modul `_train_data` dan `_val_data`. Cara ini sederhana untuk dipakai lintas fungsi tanpa parameter tambahan pada `get_batch(split)`, sesuai kontrak.

```text
text (N karakter)
      │
      ├─ 90% → train_text → CharTokenizer → train_data (N_train,)
      └─ 10% → val_text   → encode dengan tokenizer train → val_data (N_val,)
                                           │
                                           ▼
                                batch acak: (B,T) dan (B,T)
```

Untuk `T = block_size`, rentang posisi awal adalah:

```text
[0, len(data) - block_size)
```

Sehingga posisi `start + block_size` masih valid.

## Test baru

Test dummy sekarang membuktikan:

- `x.shape == y.shape == (4, 8)`.
- `y[:, :-1] == x[:, 1:]`.
- Semua ID berada di rentang `[0, vocab_size)`.
- Karakter `Z` hanya ada di bagian val dan tidak masuk tokenizer.

Hasil pengujian:

```text
3 passed
```

Made changes.

User: Periksa src/data.py (load_text, CharTokenizer, prepare_data, get_batch)
sebagai reviewer kritis. Jangan mengubah file, hanya beri daftar temuan.
Periksa: (1) apakah ada kebocoran informasi dari val ke train, termasuk
lewat tokenizer; (2) apakah get_batch bisa keluar batas indeks atau
mengembalikan shape/dtype yang salah; (3) apa yang terjadi kalau
get_batch dipanggil sebelum prepare_data; (4) apakah seed membuat batch
reproducible; (5) operasi yang tidak efisien. Untuk tiap temuan, beri
tingkat keparahan dan perbaikan minimal.

GitHub Copilot: Read [](file:///d%3A/mini-gpt-indonesia/src/data.py)

Read [](file:///d%3A/mini-gpt-indonesia/src/test_data.py)

Read [](file:///d%3A/mini-gpt-indonesia/src/config.py#50-50), lines 50 to 81

## Temuan

| # | Tingkat | Temuan | Perbaikan minimal |
|---|---|---|---|
| 1 | **Bawah** | Tidak ada kebocoran val ke train: pembagian dilakukan sebelum membuat tokenizer, dan tokenizer hanya menerima `train_text`. Karakter unik val dipetakan ke `<unk>`. | Tidak perlu perubahan; pertahankan urutan pembagian → tokenizer train → encode val. |
| 2 | **Sedang** | `prepare_data()` memperbarui tensor dan `_rng` sebelum memvalidasi panjang data. Jika persiapan gagal, state parsial dapat tersisa. | Validasi panjang train dan val sebelum assignment global serta sebelum membuat `_rng`. |
| 3 | **Bawah** | Pemanggilan `get_batch("train")` sebelum `prepare_data()` menghasilkan `RuntimeError` yang jelas. | Sudah cukup baik; perbaikan opsional adalah mengecek data berdasarkan split agar satu split yang belum siap juga dilaporkan dengan jelas. |
| 4 | **Sedang** | Seed membuat urutan batch reproducible hanya dari proses `prepare_data()` yang sama dan urutan pemanggilan yang sama. Pemanggilan train, lalu val, lalu train akan mengonsumsi generator yang sama. Selain itu, memanggil train dua kali tidak menghasilkan batch yang sama. | Gunakan dua generator terpisah atau tambahkan opsi reset RNG. |
| 5 | **Sedang** | `get_batch()` membuat `x_list` dan `y_list`, lalu memanggil `torch.stack()` dalam loop Python sebanyak $B$ kali. | Menggunakan indeks vektor lebih efisien: `base = arange(T)`, `windows = starts[:, None] + base`, lalu `x = data[windows]`, `y = data[windows + 1]`. |
| 6 | **Bawah** | `load_text()` menghitung `num_articles` dari jumlah baris dataset, bukan jumlah baris `text` yang tidak kosong. Karena `enumerate` dijalankan sebelum pemeriksaan teks, artikel kosong dapat mengurangi jumlah artikel valid yang dikembalikan. | Hentikan setelah jumlah artikel valid mencapai `num_articles`, bukan setelah memproses $N$ baris. |
| 7 | **Bawah** | `_train_shape_len()` hanya membungkus `data.numel()` dan tidak diperlukan. | Hapus wrapper dan langsung gunakan `train_data.numel()` serta `val_data.numel()`. |
| 8 | **Bawah** | Nama state data publik `train_data`, `val_data` dan `_rng` di module level dapat berubah dari modul lain. | Untuk proyek kecil ini dapat diterima; bila ingin lebih modular, gunakan class atau dictionary konfigurasi data. |

## Verifikasi get_batch

Pada jalur normal:

- Rentang `torch.randint` mencegah posisi terakhir keluar batas:
  $$0 \leq start \leq N-T-1$$
- `x` berbentuk $(B,T)$.
- `y = x` digeser satu ID ke arah masa depan.
- `dtype` adalah `torch.long`.
- Dengan `device` dari config, keduanya dipindahkan ke device tersebut.
- `prepare_data()` menolak data dengan panjang kurang dari `block_size + 1`.

Tidak ditemukan kebocoran val atau keluar batas indeks pada jalur persiapan normal.

User: Berdasarkan hasil review kritis tadi, perbaiki HANYA tiga hal di
src/data.py, tanpa mengubah signature publik (prepare_data,
get_batch(split) -> (x, y)) dan tanpa mengubah load_text dan
CharTokenizer:
(1) di prepare_data(), validasi panjang data train dan val SEBELUM
    mengubah variabel global apa pun, supaya tidak ada state parsial
    jika validasi gagal;
(2) pakai dua generator acak terpisah untuk train dan val, keduanya
    diturunkan dari seed di config, sehingga memanggil get_batch("val")
    tidak mengubah urutan batch train;
(3) hapus wrapper _train_shape_len() dan pakai numel() langsung.
Semua test yang ada harus tetap lulus. Tambahkan satu test: dengan seed
yang sama, urutan batch train sama persis meskipun di antaranya
disisipkan pemanggilan get_batch("val").

GitHub Copilot: Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#145-145), lines 145 to 260

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#260-260), lines 260 to 262






````

````


Read [](file:///d%3A/mini-gpt-indonesia/src/test_data.py#55-55), lines 55 to 86






````

````


Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v

Perbaikan selesai.

Perubahan mencakup:

- Validasi panjang train dan val dilakukan sebelum assignment global.
- Generator terpisah untuk train (`seed`) dan val (`seed + 1`).
- Wrapper `_train_shape_len()` dihapus dan memakai `numel()` langsung.
- Ditambahkan test bahwa pemanggilan val tidak mengubah urutan batch train.

Hasil pengujian:

```text
4 passed
```

Made changes.

User: Perbaiki HANYA dua hal di src/data.py, tanpa mengubah kontrak
get_batch(split) -> (x, y) berupa LongTensor (B, T) dan y = x digeser 1:
(1) di get_batch, ganti loop Python + torch.stack dengan pengindeksan
    vektor: posisi awal (B,), indeks jendela = starts[:, None] +
    arange(T), lalu x = data[windows], y = data[windows + 1]. Jelaskan
    shape tiap langkah;
(2) di load_text, hentikan iterasi setelah jumlah artikel dengan teks
    tidak kosong mencapai num_articles, bukan setelah N baris dibaca.
Test yang ada harus tetap lulus. Tambahkan test untuk (2) memakai data
dummy yang berisi artikel kosong di tengah, tanpa mengunduh dataset.

GitHub Copilot: Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#15-15), lines 15 to 55

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#220-220), lines 220 to 267

Read [](file:///d%3A/mini-gpt-indonesia/src/test_data.py)






````

````







````

````


Checked [](file:///d%3A/mini-gpt-indonesia/src/data.py), [](file:///d%3A/mini-gpt-indonesia/src/test_data.py), no problems found

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#28-28), lines 28 to 70

Read [](file:///d%3A/mini-gpt-indonesia/src/data.py#235-235), lines 235 to 268






````

````







````

````


Ran terminal command: .\.venv\Scripts\python.exe -m pytest src/test_data.py -v

Made changes.
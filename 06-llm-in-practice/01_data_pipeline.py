# ─────────────────────────────────────────────────────────────────
# Module 06 / File 01 — Data Pipeline | خط أنابيب البيانات
# نبني مدونة أدبية اصطناعية من قوالب + مقتطف كلاسيكي (ملك عام)،
# نحوّلها إلى رموز على مستوى الحروف، نقسّمها train/val،
# ثم نغلّفها في Dataset و DataLoader خاصة بـ torch.
# Templates + classic sample -> char tokenizer -> splits -> torch data.
# ─────────────────────────────────────────────────────────────────
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# مقتطف بأسلوب الكلاسيكيات — يعمل كخامة نصية حقيقية للمدونة
# A public-domain-style sample embedded as a string (our "real" text).
CLASSIC_SAMPLE = """\
The morning fog had not yet lifted from the valley when the old keeper of\
 the lighthouse climbed the spiral stairs with a lamp in one hand and a\
 letter in the other. It had been written to him by a traveller he had met\
 years before, on a bridge outside the town, and now, at last, the answer\
 had arrived. Outside, the river moved slowly through the fields, carrying\
 the last light of autumn toward the sea. He remembered the traveller's\
 words: some stories are not lost, only waiting. The keeper opened the\
 window and let the cold air fill the room. Below, a bell rang once across\
 the water, and for a moment the whole village seemed to listen. He set the\
 letter on the table beside the lamp, took up his pen, and began to write\
 the story again, the way it had been told to him on that long evening,\
 between the pages of a half-remembered book.\
"""

SUBJECTS = [
    "the traveller", "an old keeper", "a quiet river", "the lantern",
    "a wandering poet", "the winter moon", "a distant bell", "the librarian",
    "a half-forgotten map", "the last ferry", "a patient gardener", "the night wind",
]
VERBS = [
    "drifted", "remembered", "whispered", "wandered", "shimmered",
    "waited", "collected", "followed", "unfolded", " hummed", "searched", "lingered",
]
ADVERBS = [
    "slowly", "through the dark", "beneath the stars", "along the shore",
    "in silence", "between the pages", "against the wind", "near the old garden",
    "past the stone bridge", "before the rain came",
]
OBJECTS = [
    "a forgotten letter", "the last light of autumn", "a half-remembered song",
    "the shape of distant hills", "a promise kept for years", "the hush before rain",
    "an empty chair by the window", "the river's patient voice", "a key of brass",
    "the story that waited",
]
TEMPLATES = [
    "{s} {v} {a}, while {s2} {v2} {o}.",
    "In the evening, {s2} {v2} {a}, and the wind carried {o} like a story.",
    "Every winter {s} returned to {a}, and for a moment the world felt {o}.",
    "{s2} had never seen {s} {a}, and so the story was told again at night.",
    "They say {s} {v2} {a}, and whoever listens closely hears {o}.",
]


def generate_corpus(n_sentences: int = 250, seed: int = SEED) -> str:
    """Build the synthetic literary corpus from templates (نص اصطناعي أدبي)."""
    rng = random.Random(seed)
    lines = [CLASSIC_SAMPLE]
    for _ in range(n_sentences):
        t = rng.choice(TEMPLATES)
        lines.append(t.format(
            s=rng.choice(SUBJECTS), s2=rng.choice(SUBJECTS),
            v=rng.choice(VERBS), v2=rng.choice(VERBS),
            a=rng.choice(ADVERBS), o=rng.choice(OBJECTS),
        ))
    return "\n".join(lines) + "\n"


class CharTokenizer:
    """Tokenizer على مستوى الحروف (char-level, reuse of module 03 ideas)."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.itos = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)


class CharDataset(Dataset):
    """Torch dataset of (input, target) char-sequence pairs."""

    def __init__(self, data: np.ndarray, block_size: int):
        self.data = torch.from_numpy(data.astype(np.int64))
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, i: int):
        # نافذة (window) بطول block_size — وليست حرفاً واحداً!
        return (self.data[i:i + self.block_size],
                self.data[i + 1:i + 1 + self.block_size])


def build_data(data_dir: str = DATA_DIR, n_sentences: int = 250,
               n_val_sentences: int = 40, block_size: int = 64):
    """Generate corpus -> tokenize -> split -> save artifacts under data_dir."""
    os.makedirs(data_dir, exist_ok=True)
    train_text = generate_corpus(n_sentences, seed=SEED)
    val_text = generate_corpus(n_val_sentences, seed=SEED + 1)  # جمل مختلفة للتحقق

    tok = CharTokenizer(train_text + val_text)
    tok_train = np.array(tok.encode(train_text), dtype=np.int64)
    tok_val = np.array(tok.encode(val_text), dtype=np.int64)

    with open(os.path.join(data_dir, "corpus.txt"), "w", encoding="utf-8") as f:
        f.write(train_text)
    np.save(os.path.join(data_dir, "tokens_train.npy"), tok_train)
    np.save(os.path.join(data_dir, "tokens_val.npy"), tok_val)
    meta = {"vocab_size": tok.vocab_size, "stoi": tok.stoi, "block_size": block_size}
    with open(os.path.join(data_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return meta, tok_train, tok_val


def main() -> None:
    """Smoke-test the whole pipeline: build, save, load one batch."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    ap = argparse.ArgumentParser(description="Module 01: corpus + data pipeline")
    ap.add_argument("--sentences", type=int, default=250)
    ap.add_argument("--block-size", type=int, default=64)
    args = ap.parse_args()

    meta, tok_train, tok_val = build_data(
        n_sentences=args.sentences, block_size=args.block_size)
    print(f"[01] corpus: {args.sentences} sentences + classic sample")
    print(f"[01] train tokens: {len(tok_train):,} | val tokens: {len(tok_val):,}")
    print(f"[01] vocab size : {meta['vocab_size']} chars")

    # تحقق سريع: dataloader يعطي دفعات بشكل صحيح
    ds_train = CharDataset(tok_train, args.block_size)
    ds_val = CharDataset(tok_val, args.block_size)
    dl = DataLoader(ds_train, batch_size=16, shuffle=True, drop_last=True)
    xb, yb = next(iter(dl))
    print(f"[01] batch shapes: x={tuple(xb.shape)} y={tuple(yb.shape)}")
    tok = CharTokenizer.__new__(CharTokenizer)
    tok.itos = sorted(set(chr(i) for i in range(meta["vocab_size"])))
    print("[01] sample text:", repr(tok.decode(xb[0].tolist())[:70]))
    print(f"[01] saved -> {os.path.join(DATA_DIR, 'corpus.txt')}, meta.json, *.npy")


if __name__ == "__main__":
    main()
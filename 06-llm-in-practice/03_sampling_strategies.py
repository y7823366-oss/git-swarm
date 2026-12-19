# ─────────────────────────────────────────────────────────────────
# Module 06 / File 03 — Sampling Strategies | استراتيجيات التوليد
# greedy, temperature, top-k و top-p (nucleus) مكتوبة يدويًا بـ torch،
# مع مقارنة جنبًا إلى جنب لنواتج نفس الـ prompt على نفس النموذج.
# Hand-written greedy/temperature/top-k/top-p + side-by-side comparison.
# ─────────────────────────────────────────────────────────────────
import argparse
import importlib
import json
import os
import textwrap

import torch

SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CKPT_PATH = os.path.join(DATA_DIR, "ckpt.pt")


def ensure_checkpoint(data_dir: str = DATA_DIR):
    """نحمّل الـ checkpoint، وإن غاب درّبنا نموذجًا صغيرًا سريعًا."""
    if os.path.exists(CKPT_PATH):
        m02 = importlib.import_module("02_train_mini_llm")
        return m02.load_checkpoint(CKPT_PATH)
    print("[03] no checkpoint found -> building corpus + quick train")
    m01 = importlib.import_module("01_data_pipeline")
    m01.build_data(data_dir)
    m02 = importlib.import_module("02_train_mini_llm")
    _, best = m02.train_model(data_dir=data_dir, ckpt_path=CKPT_PATH,
                              steps=400, n_embd=64, n_layer=2, log_every=200)
    return m02.load_checkpoint(CKPT_PATH)


def softmax(x: torch.Tensor) -> torch.Tensor:
    x = x - x.max(dim=-1, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=-1, keepdim=True)


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """أبقِ أفضل k رمز فقط، وصفّر الباقي."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    v, _ = torch.topk(logits, k)
    return logits.masked_fill(logits < v[:, -1:], float("-inf"))


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: قصّ الذيل حتى مجموع الاحتمالات p."""
    if p >= 1.0:
        return logits
    probs = softmax(logits)
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    # أول موضع يتجاوز p يبقى، وما بعده يُصفّر
    cutoff = cum - sorted_p >= p
    keep = torch.zeros_like(sorted_p)
    keep[torch.arange(keep.size(0)), cutoff.float().argmax(dim=-1) + 1] = 1.0
    mask = keep.gather(1, sorted_idx.argsort(dim=-1)).bool()
    return logits.masked_fill(~mask, float("-inf"))


@torch.no_grad()
def sample_generate(model, prompt_ids: torch.Tensor, max_new_tokens: int,
                    temperature: float = 1.0, top_k: int = 0,
                    top_p: float = 1.0) -> torch.Tensor:
    """Generation loop with any combination of sampling strategies."""
    idx = prompt_ids.reshape(1, -1).clone()   # نضمن شكل (batch, seq)
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[:, -1, :].clone()
        if temperature <= 1e-5:  # greedy: argmax
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            logits = apply_top_k(logits, top_k)
            logits = apply_top_p(logits, top_p)
            probs = torch.nan_to_num(softmax(logits), nan=0.0)
            nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


def main() -> None:
    torch.manual_seed(SEED)
    ap = argparse.ArgumentParser(description="Module 03: sampling strategies")
    ap.add_argument("--prompt", type=str, default="the traveller ")
    ap.add_argument("--tokens", type=int, default=80)
    args = ap.parse_args()

    model, ckpt = ensure_checkpoint()
    meta = json.load(open(os.path.join(DATA_DIR, "meta.json"), encoding="utf-8"))
    stoi = {ch: i for ch, i in meta["stoi"].items()}
    itos = [None] * meta["vocab_size"]
    for ch, i in stoi.items():
        itos[i] = ch
    ids = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], dtype=torch.long)

    strategies = [  # (label, temperature, top_k, top_p)
        ("Greedy",     0.0,  0, 1.0),
        ("Temp 0.8",   0.8,  0, 1.0),
        ("Top-k 20",   0.8, 20, 1.0),
        ("Top-p 0.92", 0.8,  0, 0.92),
    ]
    results = []
    for label, t, k, p in strategies:
        out = sample_generate(model, ids, args.tokens, t, k, p)
        text = "".join(itos[i] for i in out[0].tolist())
        results.append((label, text))
        print(f"\n=== {label} " + "=" * (46 - len(label)))
        for line in textwrap.wrap(text.replace("\n", " ⏎ "), 70)[:6]:
            print("  " + line)
    print(f"\n[03] ckpt val_loss={ckpt.get('val_loss', float('nan')):.3f} | "
          f"{len(results)} strategies on the same prompt")


if __name__ == "__main__":
    main()
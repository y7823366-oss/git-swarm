# ─────────────────────────────────────────────────────────────────
# Module 06 / File 02 — Training a Mini LLM | تدريب النموذج
# نموذج GPT مصغّر ومكتفٍ بذاته: self-attention سببي + MLP،
# حلقة تدريب مع Adam وجدول LR جوبي مع warmup، تقييم على val،
# وحفظ/تحميل checkpoint عبر torch.save.
# Compact self-contained GPT + training loop + cosine schedule + ckpts.
# ─────────────────────────────────────────────────────────────────
import argparse
import importlib
import json
import math
import os
import time

import torch
import torch.nn as nn

SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CKPT_PATH = os.path.join(DATA_DIR, "ckpt.pt")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (نفس بنية الوحدة 05)."""

    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head, self.hs = n_head, n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hs).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hs)
        mask = torch.tril(torch.ones(T, T, device=x.device))  # قناع سببي
        att = att.masked_fill(mask == 0, float("-inf"))
        att = self.drop(torch.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(n_embd), CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2, self.mlp = nn.LayerNorm(n_embd), MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MiniGPT(nn.Module):
    """A compact decoder-only GPT for char-level text."""

    def __init__(self, vocab_size: int, n_embd: int = 96, n_layer: int = 3,
                 n_head: int = 4, block_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)[None]
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int = 40) -> torch.Tensor:
        """Greedy-with-temperature generation loop (توليد نص)."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def lr_at(step: int, peak: float, warmup: int, total: int) -> float:
    """Cosine decay with linear warmup (جدول معدل التعلم)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))


def train_model(data_dir: str = DATA_DIR, ckpt_path: str = CKPT_PATH,
                steps: int = 1500, batch_size: int = 32, n_embd: int = 96,
                n_layer: int = 3, peak_lr: float = 3e-3, log_every: int = 250):
    """Main training routine. Returns (model, best_val_loss)."""
    m01 = importlib.import_module("01_data_pipeline")
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):  # ابنِ المدونة عند الحاجة
        m01.build_data(data_dir)
    meta = json.load(open(meta_path, encoding="utf-8"))
    tok_train = __import__("numpy").load(os.path.join(data_dir, "tokens_train.npy"))
    tok_val = __import__("numpy").load(os.path.join(data_dir, "tokens_val.npy"))

    ds_tr, ds_va = m01.CharDataset(tok_train, meta["block_size"]), \
        m01.CharDataset(tok_val, meta["block_size"])
    from torch.utils.data import DataLoader
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, drop_last=True)

    cfg = dict(vocab_size=meta["vocab_size"], n_embd=n_embd, n_layer=n_layer,
               n_head=4, block_size=meta["block_size"])
    model = MiniGPT(**cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95))

    warmup = max(10, steps // 20)
    best, t0 = float("inf"), time.time()
    for step in range(steps):
        for g in opt.param_groups:  # تحديث LR كل خطوة
            g["lr"] = lr_at(step, peak_lr, warmup, steps)
        x, y = next(iter(dl_tr))
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % log_every == 0 or step == steps - 1:
            model.eval()
            vls = []
            with torch.no_grad():
                for i, (xv, yv) in enumerate(dl_va):
                    if i >= 20:
                        break
                    _, vl = model(xv, yv)
                    vls.append(vl.item())
            val_loss = sum(vls) / len(vls)
            model.train()
            tag = ""
            if val_loss < best:  # حفظ أفضل checkpoint
                best = val_loss
                torch.save({"model": model.state_dict(), "config": cfg,
                            "val_loss": val_loss, "step": step + 1}, ckpt_path)
                tag = "  * saved"
            print(f"[02] step {step+1:5d}/{steps} | lr {g['lr']:.5f} | "
                  f"train {loss.item():.3f} | val {val_loss:.3f}{tag}")
    print(f"[02] done in {time.time()-t0:.1f}s | best val loss {best:.3f}")
    return model, best


def load_checkpoint(path: str = CKPT_PATH):
    """Load a saved model. Returns (model, ckpt_dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MiniGPT(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def main() -> None:
    torch.manual_seed(SEED)
    ap = argparse.ArgumentParser(description="Module 02: train the mini LLM")
    ap.add_argument("--quick", action="store_true", help="small fast run")
    ap.add_argument("--steps", type=int, default=0)
    args = ap.parse_args()
    if args.quick:  # وضع سريع: ينتهي في أقل من دقيقة
        args.steps = args.steps or 400
        train_model(steps=args.steps, n_embd=64, n_layer=2)
    else:
        train_model(steps=args.steps or 1500)


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
# 06 — Mini-GPT: كل شيء مع بعض
# موديل GPT كامل: token embedding + positional embedding + N بلوكات
# transformer + LM head. ندرّبه على نصوص اصطناعية متكررة، نشاهد
# الخسارة تنخفض، ثم نطلب منه إكمال نص — GPT مصغّر بكل معنى الكلمة.

"""
06 — A complete mini-GPT, trained and sampling.

    tokens ─► token emb ─┐
                          (+) ─► [ TransformerBlock ] × N ─► LM head ─► logits
    pos ─────► pos emb  ─┘

The corpus is synthetic: sequences drawn from a small repeating pattern,
so the model has real structure to learn quickly on CPU. We:

  1. generate repetitive patterned text,
  2. train with cross-entropy (next-token prediction) for a short run,
  3. print the loss going down,
  4. sample completions from the trained model (greedy + temperature).

This is EXACTLY the GPT / LLaMA architecture (pre-norm blocks, learned
positions, tied-free LM head) at toy scale.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# Corpus: synthetic repetitive pattern text
# ---------------------------------------------------------------------------
def make_corpus(n_seq=512, seq_len=33):
    """Pattern: blocks like 'abc-' + 'xy-' repeated with rotating letters,
    so next-token prediction is learnable but not trivial."""
    vocab = [chr(ord("a") + i) for i in range(6)] + ["-", " "]
    rng = torch.Generator().manual_seed(42)

    def pick(k):
        """Pick k random letters from a-f as one string."""
        idx = torch.randint(0, 6, (k,), generator=rng)
        return "".join(vocab[i] for i in idx.tolist())

    lines = []
    for _ in range(n_seq):
        s = ""
        while len(s) < seq_len:
            s += pick(3) + "-" + pick(2) + "-"
        lines.append(s[:seq_len])
    text = "\n".join(lines)
    stoi = {c: i for i, c in enumerate(vocab)}
    stoi["\n"] = len(vocab)  # newline token
    itos = {i: c for c, i in stoi.items()}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return ids, stoi, itos, vocab + ["\n"]


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d, h, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.wq = nn.Linear(d, d); self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d); self.wo = nn.Linear(d, d)
        self.h = h
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d); self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q = self.wq(self.ln1(x)).view(B, T, self.h, D // self.h).transpose(1, 2)
        k = self.wk(self.ln1(x)).view(B, T, self.h, D // self.h).transpose(1, 2)
        v = self.wv(self.ln1(x)).view(B, T, self.h, D // self.h).transpose(1, 2)
        att = (q @ k.transpose(2, 3)) / (D // self.h) ** 0.5
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        att = self.drop(torch.softmax(att.masked_fill(~mask, float("-inf")), -1))
        ctx = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + ctx
        x = x + self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x)))))
        return x


class MiniGPT(nn.Module):
    """Token embedding + LEARNED positional embedding + N blocks + LM head.
    Same recipe as GPT-2/LLaMA (LLaMA swaps learned positions for RoPE)."""

    def __init__(self, vocab_size, block_size=64, d_model=64, n_heads=4,
                 n_layers=4, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout)
                                     for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))       # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Autoregressive loop: predict, sample, append, repeat."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -64:])        # context window
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ---------------------------------------------------------------------------
def main():
    print("building corpus...")
    ids, stoi, itos, vocab = make_corpus()
    print("corpus tokens:", ids.numel(), "| vocab:", len(vocab))
    print("sample text  :", repr("".join(itos[i] for i in ids[:40].tolist())))

    model = MiniGPT(vocab_size=len(vocab), block_size=64,
                    d_model=64, n_heads=4, n_layers=4)
    print("params:", sum(p.numel() for p in model.parameters()), "\n")

    # mini-batches: x = tokens[:-1], y = tokens[1:] (next-token prediction)
    B, T = 32, 64
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    print("=" * 64)
    print("TRAINING (next-token prediction)")
    print("=" * 64)
    for step in range(600):
        ix = torch.randint(0, ids.numel() - T, (B,))
        x = torch.stack([ids[i:i + T] for i in ix])
        y = torch.stack([ids[i + 1:i + T + 1] for i in ix])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 599:
            print(f"  step {step:3d} | loss {loss.item():.4f}")
    print("comment: random baseline loss = ln(vocab) ~", round(torch.log(torch.tensor(len(vocab))).item(), 2))

    print()
    print("=" * 64)
    print("SAMPLING")
    print("=" * 64)
    model.eval()
    for temp in (1.0, 0.7):
        seed_txt = "abc"
        ctx = torch.tensor([[stoi[c] for c in seed_txt]])
        out = model.generate(ctx, max_new_tokens=30, temperature=temp)
        completion = "".join(itos[i] for i in out[0].tolist())
        print(f"  temperature {temp}: {completion}")
    print("comment: the model learned the pattern's statistics — structure,")
    print("         letter frequencies, the '-' rhythm — and invents new text.")

    # ============================== 🏋️ EXERCISES ==============================
    # 1. Train longer (3000 steps) and d_model=128, n_layers=6. How far does
    #    loss fall below the ln(vocab) baseline? Print loss every 250 steps.
    #
    # 2. Replace learned pos_emb with the sinusoidal encoding from module 04.
    #    Does training still work? Which do you prefer at this scale?
    #
    # 3. Tie the weights: lm_head.weight = tok_emb.weight (standard in GPT-2).
    #    Count saved parameters and retrain. Any quality difference?
    #
    # 4. Generate with temperature 0.2 and 2.0 side by side for 60 tokens.
    #    Describe the difference: repetition vs diversity.
    #
    # 5. Replace the random corpus with your own repeated text (e.g. 40 lines
    #    of a poem). Retrain and sample — the model should memorize the style.


if __name__ == "__main__":
    main()
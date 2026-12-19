# -*- coding: utf-8 -*-
# 04 — Multi-head attention in PyTorch
# نفس انتباه الملف السابق لكن بـ torch: head واحد ثم رؤوس متعددة،
# كل رأس يتعلم علاقة مختلفة (نحو/معنى/مسافة...). مع LayerNorm
# ومعالجة المواضع (positional encoding) لأن الانتباه لا يعرف الترتيب.

"""
04 — Single-head then MULTI-HEAD attention in PyTorch.

Multi-head = run `h` independent attentions in parallel on low-rank
projections, concatenate, project back:

    head_i = Attention(X Wq_i, X Wk_i, X Wv_i)      (dim/h per head)
    MHA    = Concat(head_1..head_h) W_o

Each head sees a different slice of the representation -> different
"relations" (syntactic, positional, semantic...). Also here:

  * LayerNorm — stabilize each token vector before attention.
  * Positional information — attention is permutation-invariant, so we
    ADD sinusoidal position encodings (or learned positions) to embeddings.

CPU, seeded, tiny sizes — prints shapes and a quick head-diversity check.
"""

import math

import torch
import torch.nn as nn

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# Sinusoidal positional encoding (the original "Attention is All You Need")
# ---------------------------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic (no learning) position vectors:
       PE(pos, 2k)   = sin(pos / 10000^(2k/d))
       PE(pos, 2k+1) = cos(pos / 10000^(2k/d))
    Different frequencies per dimension -> unique fingerprint per position,
    and linear combinations of positions are also linear (nice for generalizing).
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position / div)
        pe[:, 1::2] = torch.cos(position / div)
        self.register_buffer("pe", pe)  # buffer: not a parameter, saved with model

    def forward(self, x):               # x : (batch, T, d)
        return x + self.pe[: x.size(1)]


# ---------------------------------------------------------------------------
# Single-head attention (torch)
# ---------------------------------------------------------------------------
class SingleHeadAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.d = d_model

    def forward(self, x, mask=None):
        B, T, D = x.shape
        Q, K, V = self.wq(x), self.wk(x), self.wv(x)
        # (B, T, D) @ (B, D, T) -> (B, T, T) match table
        scores = Q @ K.transpose(1, 2) / math.sqrt(self.d)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return self.wo(weights @ V), weights


# ---------------------------------------------------------------------------
# Multi-head attention (torch) — split/merge the heads with view+transpose
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """h heads of size d_model/h, computed with ONE big matmul each for
    Q/K/V then reshaped — this is exactly how nn.MultiheadAttention works."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.d_head_sqrt = math.sqrt(self.d_head)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        # 1) project everything at once
        Q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.wk(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.wv(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        # shapes now: (B, heads, T, d_head) — attention runs per head in parallel
        scores = Q @ K.transpose(2, 3) / self.d_head_sqrt
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        ctx = (weights @ V)  # (B, heads, T, d_head)
        # 2) merge heads: transpose back then flatten
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(ctx), weights


# ---------------------------------------------------------------------------
def causal_mask(T, device="cpu"):
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))


def demos():
    B, T, D, H = 2, 6, 16, 4

    print("=" * 64)
    print("1) SINGLE-HEAD ATTENTION")
    print("=" * 64)
    x = torch.randn(B, T, D)
    single = SingleHeadAttention(D)
    out, w = single(x, mask=causal_mask(T))
    print("input  :", tuple(x.shape), " (B, T, D)")
    print("output :", tuple(out.shape))
    print("attn weights (batch 0): one matrix per head position:")
    print(w[0].detach().numpy().round(3))
    print("comment: (T, T) table; row sums = 1; upper triangle = 0 (causal).")

    print()
    print("=" * 64)
    print(f"2) MULTI-HEAD ATTENTION (h = {H})")
    print("=" * 64)
    mha = MultiHeadAttention(D, H)
    out, w = mha(x, mask=causal_mask(T))
    print("output        :", tuple(out.shape))
    print("weights shape :", tuple(w.shape), " (B, heads, T, T)")
    print("per-head row sums (should all be 1.0):")
    print(w[0].sum(-1).mean(-1).detach().numpy().round(4))

    print()
    print("=" * 64)
    print("3) HEAD DIVERSITY CHECK")
    print("=" * 64)
    # عند التهيئة العشوائية: كل رأس يكتشف نمطاً مختلفاً (اختلاف المصفوفات)
    pair_sim = []
    for i in range(H):
        for j in range(i + 1, H):
            # تشابه أنماط الانتباه بين الرأسين
            a = w[0, i].flatten()
            b = w[0, j].flatten()
            a = (a - a.mean()) / (a.std() + 1e-9)
            b = (b - b.mean()) / (b.std() + 1e-9)
            pair_sim.append(float((a * b).mean()))
    print("correlation of attention patterns between head pairs:")
    print("  ", [round(s, 3) for s in pair_sim])
    print("comment: low values = heads found different patterns.")
    print("         (After training on real data they specialize further.)")

    print()
    print("=" * 64)
    print("4) LAYER NORM + POSITIONAL ENCODING")
    print("=" * 64)
    ln = nn.LayerNorm(D)
    pos = SinusoidalPositionalEncoding(D)
    raw = torch.randn(B, T, D)                 # token embeddings (no order info)
    x1 = pos(raw)                              # add position fingerprint
    x2 = ln(x1)                                # normalize per token
    print("raw emb   [0, 0, :4] :", raw[0, 0, :4].detach().numpy().round(4))
    print("+ pos enc [0, 0, :4] :", x1[0, 0, :4].detach().numpy().round(4))
    print("LayerNorm mean/std   :", float(x2[0, 0].mean()), round(float(x2[0, 0].std()), 4))
    # إثبات أن الانتباه وحده لا يرى الترتيب:
    sh = torch.randn(B, T, D)
    perm = torch.tensor([3, 0, 2, 4, 1, 5])
    _, wA = mha(ln(pos(sh)), mask=causal_mask(T))
    _, wB = mha(ln(pos(sh[:, perm])), mask=causal_mask(T))
    print("same rows of attention for permuted input (pos encoding works):")
    print("   w[t2] after shuffle == w[perm[2]] before:",
          torch.allclose(wB[0, 0, perm[2]], wA[0, 0, 2], atol=1e-5))


def main():
    demos()

    # ============================== 🏋️ EXERCISES ==============================
    # 1. Set n_heads = D (so d_head = 1). Print the weights of ALL heads for
    #    batch 0. Is each head's softmax row now one-hot-ish? Why?
    #
    # 2. Remove the causal mask and check that attention row sums are still
    #    1 but the upper triangle is non-zero. Then remove LayerNorm, feed
    #    x with std ~ 100 and watch softmax saturation (max weight ~ 1.0).
    #
    # 3. Replace SinusoidalPositionalEncoding with LEARNED positions
    #    (nn.Embedding(max_len, d_model)). Train both for 200 steps on a
    #    copy task (predict next token in a repeating pattern) and compare.
    #
    # 4. Count parameters: MultiHeadAttention(D=16, H=4) vs SingleHead(D=16).
    #    Print both totals — they should be EQUAL. Why does multi-head add
    #    no extra parameters, only reshaping?
    #
    # 5. Implement pre-norm vs post-norm (LayerNorm before vs after the
    #    residual) and print the gradient norm of wq for both. Pre-norm is
    #    what GPT-2/LLaMA use — see which trains more stably.


if __name__ == "__main__":
    main()
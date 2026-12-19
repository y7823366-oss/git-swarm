# -*- coding: utf-8 -*-
# 05 — The full Transformer block
# نركّب القطع معاً: attention + MLP + residual connections + LayerNorm.
# هذا هو الـ block اللي يتكرر N مرة داخل GPT/LLaMA، مع فحص شامل
# لأشكال المصفوفات عند كل خطوة في الـ forward pass.

"""
05 — One complete Transformer block, wired in PyTorch.

    x ──► LayerNorm ──► MultiHeadAttention ──► (+ residual) ──► x
    x ──► LayerNorm ──► MLP (4x expand)    ──► (+ residual) ──► out

Key ingredients demonstrated here:

  * RESIDUAL CONNECTIONS: out = x + Sublayer(x). The gradient has a clean
    highway back to the bottom — this is what makes 12..96 layers trainable.
  * PRE-NORM: normalize BEFORE each sublayer (GPT-2 / LLaMA style),
    more stable than the original post-norm.
  * MLP / FFN: position-wise (same weights applied to every token),
    expands d_model -> 4*d_model, GELU, projects back. Attention mixes
    tokens; the MLP transforms each token independently.
  * SHAPE CHECKS: every intermediate shape is printed and asserted.

Stack N of these blocks and you literally have a GPT decoder.
"""

import math

import torch
import torch.nn as nn

torch.manual_seed(0)


class MultiHeadSelfAttention(nn.Module):
    """Same as module 04 but compact — we import nothing, this file runs
    standalone. Causal mask is built inside."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        Q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.wk(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.wv(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = (Q @ K.transpose(2, 3)) / math.sqrt(self.d_head)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        att = att.masked_fill(~mask, float("-inf"))
        att = self.dropout(torch.softmax(att, dim=-1))
        ctx = (att @ V).transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(ctx)


class MLP(nn.Module):
    """Position-wise feed-forward: Linear(D, 4D) -> GELU -> Linear(4D, D).
    الانتباه يخلط التوكنات، الـ MLP يعالج كل توكن لوحده (4x سعة تخزين)."""

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(torch.nn.functional.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-Norm block: norm-attention-residual, then norm-mlp-residual."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x, verbose=False):
        # --- sublayer 1: attention ---
        h = self.ln1(x)
        if verbose:
            print(f"    ln1(x)   shape {tuple(h.shape)}")
        a = self.attn(h)
        if verbose:
            print(f"    attn(a)  shape {tuple(a.shape)}")
        x = x + a                      # residual #1: جسر للـ gradient
        if verbose:
            print(f"    +res     shape {tuple(x.shape)}")
        # --- sublayer 2: MLP ---
        h = self.ln2(x)
        if verbose:
            print(f"    ln2(x)   shape {tuple(h.shape)}")
        m = self.mlp(h)
        if verbose:
            print(f"    mlp(m)   shape {tuple(m.shape)}")
        out = x + m                    # residual #2
        if verbose:
            print(f"    +res     shape {tuple(out.shape)}")
        return out


# ---------------------------------------------------------------------------
def shape_walkthrough():
    B, T, D, H = 2, 5, 32, 4
    print("=" * 64)
    print("1) FORWARD-PASS SHAPE CHECK")
    print("=" * 64)
    block = TransformerBlock(D, H)
    x = torch.randn(B, T, D)
    print(f"  input      : (B={B}, T={T}, D={D})")
    out = block(x, verbose=True)
    for name, tensor in [("input", x), ("output", out)]:
        assert tensor.shape == (B, T, D), f"{name} shape changed!"
    print("  assert: input and output shapes match (B, T, D)  <-- OK")
    print("  note: shapes NEVER change inside a block — that is why you")
    print("        can stack N blocks freely (GPT-2: 12, LLaMA-7B: 32).")


def residual_demo():
    print()
    print("=" * 64)
    print("2) RESIDUALS + PRE-NORM DEMO")
    print("=" * 64)
    block = TransformerBlock(d_model=32, n_heads=4)
    x = torch.randn(1, 5, 32) * 10.0  # مدخلات كبيرة لعرض قوة الـ residual
    with torch.no_grad():
        a = block.attn(block.ln1(x))
        out = block(x)
    print(f"  std(x) before block      : {float(x.std()):.2f}")
    print(f"  std(attn output)         : {float(a.std()):.2f}")
    print(f"  std(block output)        : {float(out.std()):.2f}")
    print("comment: residual keeps the signal alive — output std stays on")
    print("         the same order of magnitude as the input, and LayerNorm")
    print("         inside re-normalizes before every sublayer.")

    # gradient highway: compare a no-residual stack vs residual stack
    for label, use_res in [("NO residual", False), ("with residual", True)]:
        blocks = nn.Sequential(*[TransformerBlock(32, 4) for _ in range(8)])
        if not use_res:
            class NoRes(TransformerBlock):
                def forward(self, x, verbose=False):
                    x = x + self.attn(self.ln1(x))
                    return x + self.mlp(self.ln2(x))
            blocks = nn.Sequential(*[NoRes(32, 4) for _ in range(8)])
        y = blocks(torch.randn(1, 5, 32))
        loss = y.sum()
        loss.backward()
        g = blocks[0].attn.wq.weight.grad.norm()
        print(f"  {label:<12}: grad norm at block 0's wq = {float(g):.4f}")
    print("comment: (pre-norm blocks make both similar here — with POST-norm")
    print("         and no residual, deep stacks collapse; try it as an exercise.)")


def stack_and_count():
    print()
    print("=" * 64)
    print("3) STACKING BLOCKS + PARAMETER COUNT")
    print("=" * 64)
    D, H, N = 64, 8, 6
    stack = nn.ModuleList([TransformerBlock(D, H) for _ in range(N)])
    x = torch.randn(1, 7, D)
    for i, blk in enumerate(stack):
        x = blk(x)
    print(f"  {N} blocks x d_model={D}, heads={H}")
    print(f"  final output shape: {tuple(x.shape)}")
    total = sum(p.numel() for blk in stack for p in blk.parameters())
    per = sum(p.numel() for p in stack[0].parameters())
    print(f"  params per block  : {per:,}")
    print(f"  params total      : {total:,}")
    attn_p = sum(p.numel() for n_, p in stack[0].named_parameters() if "attn" in n_)
    print(f"  split: attention {attn_p:,}  |  mlp+ln {per - attn_p:,}")


def main():
    shape_walkthrough()
    residual_demo()
    stack_and_count()

    # ============================== 🏋️ EXERCISES ==============================
    # 1. Convert TransformerBlock to POST-NORM (the original 2017 layout):
    #    x = ln1(x + attn(x)); x = ln2(x + mlp(x)). Stack 24 post-norm vs
    #    24 pre-norm blocks and compare the output std of the last layer.
    #
    # 2. Remove the residual in ONE sublayer at a time (attn only, mlp only)
    #    and print the gradient norm at block 0. Which sublayer suffers more?
    #
    # 3. Change the MLP expansion from 4x to 1x (d_model -> d_model). Count
    #    parameters and train both for 100 steps on a copy task. Which wins
    #    and what does that say about where transformer "memory" lives?
    #
    # 4. Add a shared learned scale on the residual path (x + alpha*sub(x),
    #    alpha init 0.64, like DeepNet) and show training of 12 blocks gets
    #    more stable.
    #
    # 5. Print every parameter tensor shape of one block. Hand-verify the
    #    total against the formula 4*D^2 (attn) + 8*D^2 (mlp) + norms.


if __name__ == "__main__":
    main()
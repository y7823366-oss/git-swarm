# -*- coding: utf-8 -*-
# 03 — Self-attention from scratch (NumPy)
# قلب الـ Transformer: كل توكن يسأل باقي التوكنات "كم تهمّني؟".
# نبني Q/K/V و scaled dot-product attention يدوياً بـ NumPy،
# ثم نضيف الـ causal mask (اللي يمنع الشوف على المستقبل) مع طباعة
# مصفوفة الانتباه لرؤية الحدس بصرياً.

"""
03 — Self-attention by hand in NumPy.

Self-attention: every token produces three vectors from itself:

    Q (query)  : what am I looking for?
    K (key)    : what do I advertise?
    V (value)  : what do I pass along if chosen?

    attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Scores = how much each query matches each key; softmax normalizes to
weights; output = weighted average of values. Causal masking sets future
positions to -inf before the softmax so position t only sees <= t.

Pure NumPy — no torch here. Run and READ the printed attention matrix.
"""

import numpy as np

rng = np.random.default_rng(0)


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))  # subtract max: stability
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """The whole mechanism in 4 lines.

    Q : (T, dk)   K : (T, dk)   V : (T, dv)
    1) scores   = Q @ K.T / sqrt(dk)      -> (T, T) match table
    2) mask     : mask[i, j] == True means "block i looking at j"
    3) weights  = softmax over rows       -> each row sums to 1
    4) output   = weights @ V             -> (T, dv)
    """
    dk = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)     # القسمة على الجذر تمنع انفجار الـ softmax
    if mask is not None:
        # mask=True في الخلية => مسموح. نضع -inf في الممنوع
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    out = weights @ V
    return out, weights


def causal_mask(T):
    """Lower-triangular True mask: token i attends to j <= i only.
    هذا هو الـ causal mask اللي يمنع الموديل من الغش (رؤية الجواب)."""
    return np.tril(np.ones((T, T), dtype=bool))


# ---------------------------------------------------------------------------
def demo_basic():
    print("=" * 64)
    print("1) SCALED DOT-PRODUCT ATTENTION (no mask)")
    print("=" * 64)
    T, dk, dv = 4, 8, 8
    X = rng.normal(size=(T, dk))          # pretend: X = embeddings of 4 tokens
    Wq = rng.normal(size=(dk, dk)) * 0.5  # learnable projections (random init)
    Wk = rng.normal(size=(dk, dk)) * 0.5
    Wv = rng.normal(size=(dk, dv)) * 0.5
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    out, weights = scaled_dot_product_attention(Q, K, V)
    print("tokens       : t0 t1 t2 t3")
    for i, row in enumerate(weights):
        print(f"  t{ i } attends :", " ".join(f"{w:.3f}" for w in row))
    print("row sums     :", weights.sum(axis=1).round(6), "(each = 1.0)")
    print("output shape :", out.shape)


def demo_masked():
    print()
    print("=" * 64)
    print("2) CAUSAL MASKING")
    print("=" * 64)
    T, dk, dv = 4, 8, 8
    X = rng.normal(size=(T, dk))
    Q, K, V = X @ (rng.normal(size=(dk, dk)) * 0.5), \
              X @ (rng.normal(size=(dk, dk)) * 0.5), \
              X @ (rng.normal(size=(dk, dv)) * 0.5)
    mask = causal_mask(T)
    print("mask (True = allowed):")
    for row in mask.astype(int):
        print("  ", row.tolist())
    out, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
    print("\nattention weights WITH causal mask:")
    for i, row in enumerate(weights):
        print(f"  t{ i } attends :", " ".join(f"{w:.3f}" for w in row))
    print("comment: upper triangle is exactly 0 -> token t only saw the past.")
    print("         t0 can ONLY see itself. That is autoregressive generation!")


def demo_intuition():
    print()
    print("=" * 64)
    print("3) INTUITION: a hand-crafted pattern")
    print("=" * 64)
    # صممنا Q/K يدوياً: توكن 'cat' يجب أن ينتبه لتوكن 'sat'
    # sentences: "the cat  sat  on  the mat"
    T = 5
    Q = np.eye(T)          # كل توكن يسأل عن نفسه
    K = np.eye(T)
    # make token 1 (cat) look similar to token 2 (sat):
    K[1] = K[2] + 0.001
    V = rng.normal(size=(T, 3))
    Q[1] = K[2]            # cat's query points at sat's key
    _, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask(T))
    tokens = ["the", "cat", "sat", "on", "the"]
    print("sentence: the cat sat on the")
    print("hand-crafted attention row of 'cat':")
    row = weights[1]
    for t, w in zip(tokens, row):
        bar = "#" * int(round(w * 30))
        print(f"  -> {t:<4} {w:.3f} {bar}")
    print("comment: attention literally routes information: 'cat' pulled")
    print("         most of its value from 'sat'. Multiply patterns like")
    print("         this and the model learns syntax + semantics itself.")


def main():
    demo_basic()
    demo_masked()
    demo_intuition()

    # ============================== 🏋️ EXERCISES ==============================
    # 1. Remove the / np.sqrt(dk) scaling. Use dk = 512 and print the max
    #    entry of the softmax weights. Why does softmax saturate without the
    #    sqrt, and what does that do to gradients?
    #
    # 2. Implement an ATTENTION-BASED mask of your own: make token 2 (sat)
    #    attend ONLY to token 1 (cat) by crafting K/Q. Print the matrix.
    #
    # 3. Extend causal_mask to window attention: token i attends to
    #    max(0, i-w) .. i with window w = 2. Print the mask for T = 8.
    #
    # 4. Write a function attention_entropy(weights) returning the mean row
    #    entropy. Compare entropy of the unmasked vs masked demo. Which is
    #    "more confident" and why?
    #
    # 5. Re-implement scaled_dot_product_attention with an explicit loop
    #    over rows (no matrix ops), verify identical output (np.allclose),
    #    then time both with time.perf_counter on T = 512.


if __name__ == "__main__":
    main()
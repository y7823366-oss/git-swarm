# -*- coding: utf-8 -*-
# 02 — Embeddings
# التوكن id مجرد رقم، والـ embedding هو تحويله لمتجه معناه رقمي.
# نقارن one-hot (بلا تعلم) بـ embedding matrix (يتعلم بالـ gradient)،
# ونستخدم nn.Embedding في PyTorch ونقيس تشابه المتجهات.

"""
02 — Embeddings: from one-hot to learned vectors.

A token id is meaningless as a number (id 7 is not "more" than id 3).
An embedding maps each token to a dense vector that the model LEARNS, so
that similar tokens end up geometrically close (cosine similarity high).

Topics:
  1. One-hot encoding — exact but huge and orthogonal (zero similarity).
  2. The word2vec idea — "a word is known by the company it keeps":
     learn vectors so that context predicts the word (skip-gram).
  3. nn.Embedding in torch — it IS just a lookup matrix, trained by backprop.
  4. Similarity — cosine similarity between learned embeddings.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)

VOCAB = ["king", "queen", "man", "woman", "cat", "dog", "run", "walk",
         "paris", "london", "france", "england"]
STOI = {w: i for i, w in enumerate(VOCAB)}


# ---------------------------------------------------------------------------
# 1. One-hot vs embedding matrix
# ---------------------------------------------------------------------------
def one_hot_demo():
    print("=" * 60)
    print("1) ONE-HOT vs EMBEDDING")
    print("=" * 60)
    V = len(VOCAB)
    oh = torch.zeros(V, V)
    oh[STOI["cat"], 0] = 1.0
    oh[STOI["dog"], 1] = 1.0
    print("one-hot 'cat' row (first 12 dims):", oh[STOI['cat']].tolist())
    # cosine بين أي توكنين مختلفين = صفر! كل المتجهات عمودية
    cos_oh = F.cosine_similarity(oh[STOI["cat"]], oh[STOI["dog"]], dim=0)
    print("cosine(cat, dog) with one-hot     :", float(cos_oh))
    print("problem: V dims per token, no similarity, no learning.")

    emb = nn.Embedding(V, 4)  # مصفوفة (V x 4) قابلة للتعلم
    print("\nnn.Embedding(12, 4) is literally a Parameter of shape:",
          tuple(emb.weight.shape))
    cos_e = F.cosine_similarity(emb.weight[STOI["cat"]],
                                emb.weight[STOI["dog"]], dim=0)
    print("cosine(cat, dog) with random embeddings:", round(float(cos_e), 4))
    print("comment: at init, similarity is random noise — training shapes it.")


# ---------------------------------------------------------------------------
# 2. word2vec-style idea: predict context words (tiny skip-gram)
# ---------------------------------------------------------------------------
def context_predictor_demo():
    print()
    print("=" * 60)
    print("2) WORL2VEC IDEA: predict a neighbor from context")
    print("=" * 60)
    # sentences as (center, context) pairs
    pairs = [
        ("king", "queen"), ("queen", "king"),
        ("man", "woman"), ("woman", "man"),
        ("cat", "dog"), ("dog", "cat"),
        ("paris", "london"), ("london", "paris"),
    ]
    center = torch.tensor([STOI[c] for c, _ in pairs])
    neigh = torch.tensor([STOI[n] for _, n in pairs])

    # embedding + embedding مضايف (context): نفس الفكرة ببساطة
    emb = nn.Embedding(len(VOCAB), 8)
    ctx = nn.Embedding(len(VOCAB), 8)
    opt = torch.optim.SGD(list(emb.parameters()) + list(ctx.parameters()), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()

    for step in range(300):
        logits = emb(center) @ ctx.weight.t()  # (batch, V) scores
        loss = loss_fn(logits, neigh)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  step {step:3d}  loss {loss.item():.4f}")

    print("\ncosine similarity of LEARNED embeddings (dim=8):")
    for a, b in [("king", "queen"), ("cat", "dog"), ("king", "cat"),
                 ("paris", "london"), ("man", "woman")]:
        va = emb.weight[STOI[a]]
        vb = emb.weight[STOI[b]]
        print(f"  cos({a:>6}, {b:<6}) = {float(F.cosine_similarity(va, vb, dim=0)):+.4f}")
    print("comment: pairs that co-occur are pulled together by the loss.")


# ---------------------------------------------------------------------------
# 3. nn.Embedding in torch — it is a lookup
# ---------------------------------------------------------------------------
def embedding_lookup_demo():
    print()
    print("=" * 60)
    print("3) nn.Embedding IS A LOOKUP TABLE")
    print("=" * 60)
    emb = nn.Embedding(len(VOCAB), 5)
    ids = torch.tensor([STOI["cat"], STOI["dog"], STOI["cat"]])
    vecs = emb(ids)  # forward = gather rows
    print("token ids :", [f"{i} ({VOCAB[i]})" for i in ids.tolist()])
    print("shape     :", tuple(vecs.shape), "-> (batch, dim)")
    print("row 0 == row 2 (both 'cat'):", torch.equal(vecs[0], vecs[2]))
    #等价 manual indexing — same thing:
    manual = emb.weight[ids]
    print("same as emb.weight[ids]    :", torch.equal(vecs, manual))

    # gradient flows ONLY into the rows that were looked up (sparse-ish)
    vecs.sum().backward()
    used_rows = (emb.weight.grad.abs().sum(dim=1) > 0).nonzero().flatten().tolist()
    print("rows receiving gradient    :", [VOCAB[i] for i in used_rows])


# ---------------------------------------------------------------------------
# 4. Similarity: train a bit and measure structure
# ---------------------------------------------------------------------------
def similarity_demo():
    print()
    print("=" * 60)
    print("4) SIMILARITY STRUCTURE")
    print("=" * 60)
    emb = nn.Embedding(len(VOCAB), 16)
    nn.init.normal_(emb.weight)
    sim = emb.weight @ emb.weight.t()  # cosine-like matrix (dim 16, unnormalized)
    sim = F.normalize(sim, p=2, dim=1)
    names = VOCAB
    print("similarity matrix (top match for each token):")
    for i, w in enumerate(names):
        j = int(sim[i].argmax())
        if i != j:
            print(f"  nearest to {w:<7} : {names[j]:<7} ({float(sim[i, j]):+.3f})")
    print("comment: at random init, neighbors are noise — after training on")
    print("         real text they become semantic (king-queen ~ man-woman).")


def main():
    one_hot_demo()
    context_predictor_demo()
    embedding_lookup_demo()
    similarity_demo()

    # ============================== 🏋️ EXERCISES ==============================
    # 1. Increase the embedding dim in the skip-gram demo to 32 and train
    #    1000 steps. Do cosines sharpen toward +1? Print the matrix of ALL
    #    pairwise similarities at the end.
    #
    # 2. Replace the hand-made pairs with real co-occurrence counting over a
    #    corpus: build the (center, neighbor) pairs from the Module-01 corpus
    #    using a window of 2 tokens on each side. Retrain and compare.
    #
    # 3. Why can a one-hot vector never give similarity 0.8 for cat/dog,
    #    while embeddings can? Prove it: one-hot vectors of different tokens
    #    always satisfy dot = 0. Write the 3-line proof as a comment.
    #
    # 4. Initialize nn.Embedding with all-equal rows. Train the skip-gram
    #    demo. What breaks (symmetry problem) and what is the fix?
    #
    # 5. Add a bias to the similarity: logits = emb @ ctx.t() + b. Why do
    #    real language models need a bias in the LM head?


if __name__ == "__main__":
    main()
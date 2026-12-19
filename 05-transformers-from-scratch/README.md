# Module 05 — Transformers from Scratch 🤖

<!--
هذا الموديول هو قلب الكورس: من أساسيات معالجة اللغة (Tokenization)
نصل خطوة بخطوة إلى موديل Transformer كامل في PyTorch —
نفس المعمارية التي بُني عليها GPT و LLaMA و Claude و几乎所有 LLMs.
-->

## Overview (English)

This module is the heart of the course. Starting from raw text and NLP
fundamentals, we build — piece by piece, **without any NLP library** — a
complete GPT-style Transformer in PyTorch. Every component (tokenizer,
embeddings, attention, layer norm, residual connections, MLP) is implemented
from scratch or wired by hand, so nothing stays a black box.

By the end you will have written the **exact architecture of GPT/LLaMA**:
token embedding + positional information + stacked blocks of
(multi-head self-attention + MLP with residuals) + a language-model head,
trained to generate text on a tiny synthetic corpus.

## Prerequisites

- Module 01 (Python) and Module 03 (NumPy basics) completed.
- Knowledge of PyTorch basics (tensors, autograd, `nn.Module`) — Module 04.

## Install

```bash
pip install torch numpy
```

That's it. No `tokenizers`, no `transformers`, no `spacy` — only `torch` and `numpy`.

## Study Order

| # | File | What it teaches |
|---|------|-----------------|
| 1 | `01_tokenization.py` | Character → word → Byte-Pair Encoding tokenizers from scratch |
| 2 | `02_embeddings.py` | One-hot vs learned embeddings, `nn.Embedding`, similarity |
| 3 | `03_attention_from_scratch.py` | Q/K/V, scaled dot-product attention, causal masking — pure NumPy |
| 4 | `04_multihead_attention_torch.py` | Single-head → multi-head attention in PyTorch, LayerNorm, positions |
| 5 | `05_transformer_block.py` | Full block: attention + MLP + residuals + LayerNorm, shape checks |
| 6 | `06_mini_gpt.py` | A complete mini-GPT trained on synthetic text, loss goes down, it samples |

Run each file directly:

```bash
python 01_tokenization.py
python 02_embeddings.py
# ...
python 06_mini_gpt.py
```

All files are CPU-only, seeded (`torch.manual_seed(0)`), and finish in seconds
to a minute.

## How to study this module

1. Read the Arabic header comment of each file first — it states the goal.
2. Run the file, read the printed output line by line.
3. Open the code top-to-bottom; inline comments (Arabic + English) explain *why*, not just *what*.
4. Do the 🏋️ EXERCISES at the bottom of each file — they are the real learning.

## The big picture

```
text ──► tokens (BPE) ──► token ids ──► embeddings (+ position)
     ──► [ attention + MLP ] × N blocks ──► LM head ──► logits over vocab
```

Every arrow in that diagram is a file in this module.

---

**TL;DR (English):** six runnable scripts that take you from "what is a token?"
to a trained, sampling mini-GPT with the exact GPT/LLaMA architecture.
Install `torch` + `numpy`, run in order, do the exercises.

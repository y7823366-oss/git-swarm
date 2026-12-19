# ─────────────────────────────────────────────────────────────────
# Module 06 / File 05 — Instruction Fine-Tuning | الضبط الدقيق
# الفكرة: بدل توليد نصوص أدبية، نعلّم النموذج "سؤال ← رد" عبر
# حزمة format واحدة. هنا حلقة يدوية بـ torch فقط، ومع خيار
# transformers Trainer إن كان مثبتًا (try/except import).
# Instruction fine-tuning: hand-rolled torch loop + optional HF path.
# ─────────────────────────────────────────────────────────────────
import argparse
import importlib
import json
import os

import numpy as np
import torch

SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# مجموعة تعليمات اصطناعية صغيرة (instruction dataset)
INSTRUCTIONS = [
    ("Greet the traveller.", "Welcome, traveller. The road is long but the lamp is lit."),
    ("Greet the keeper.", "Welcome, keeper. The stairs are steep but the letter is worth it."),
    ("Define attention in one sentence.",
     "Attention lets every token look at other tokens and weigh what matters."),
    ("What is temperature in sampling?",
     "Temperature rescales the logits: low values are sharp, high values are random."),
    ("What is top-p sampling?",
     "Top-p keeps the smallest set of tokens whose cumulative probability reaches p."),
    ("Summarize the classic sample.",
     "A keeper reads an old letter by lamp-light and writes the story again."),
    ("Name the two halves of a transformer block.",
     "A causal self-attention layer and a position-wise MLP, each with LayerNorm."),
    ("What does the causal mask do?",
     "It stops each position from attending to future positions."),
    ("Where does the traveller come from?",
     "He comes from beyond the bridge, carrying news of the sea."),
    ("What did the keeper find?",
     "He found a letter, and with it a brass key of no certain age."),
    ("Complete: cosine schedule warms up then ...",
     "then decays smoothly toward zero across training."),
    ("Which optimizer does this course use?",
     "AdamW, with betas (0.9, 0.95) and gradient clipping."),
    ("Why train a validation split?",
     "To measure generalization loss, not memorization loss."),
    ("What is a checkpoint?",
     "A torch.save bundle of weights, config and metrics you can reload."),
    ("Describe the corpus in one line.",
     "Literary sentences from templates plus a classic-style sample."),
    ("What is RAG?",
     "Retrieval-augmented generation: fetch context, stuff it into the prompt."),
    ("Name a retrieval method without vector DBs.",
     "Char n-gram TF-IDF with cosine similarity in numpy."),
    ("What is fine-tuning?",
     "Continuing pretraining on a small task-shaped dataset."),
    ("Say goodnight to the river.",
     "Goodnight, river. Carry the last light of autumn to the sea."),
    ("What is the block size?",
     "The maximum number of tokens the model attends to at once."),
]


def format_example(instr: str, resp: str) -> str:
    """التنسيق الموحّد الذي يتعلمه النموذج."""
    return f"### Instruction:\n{instr}\n### Response:\n{resp}\n\n"


def build_sequence(block_size: int) -> np.ndarray:
    """اربط كل الأمثلة في تسلسل حروف واحد للنافذة التدريبية."""
    m01 = importlib.import_module("01_data_pipeline")
    text = "".join(format_example(i, r) for i, r in INSTRUCTIONS)
    stoi = json.load(open(os.path.join(DATA_DIR, "meta.json"),
                          encoding="utf-8"))["stoi"]
    ids = [stoi.get(c, 0) for c in text]
    ids += [ids[0]] * max(0, block_size - len(ids) % block_size)  # حشو بسيط
    return np.array(ids, dtype=np.int64)


def finetune(steps: int = 600, batch_size: int = 8, lr: float = 1e-3):
    """الحلقة اليدوية: نبدأ من الـ checkpoint ونواصل التدريب عليه."""
    m02 = importlib.import_module("02_train_mini_llm")
    model, _ = m02.load_checkpoint(m02.CKPT_PATH)  # نبدأ من النموذج الأساسي
    seq = build_sequence(model.block_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
    rng = np.random.default_rng(SEED)
    model.train()
    for step in range(steps):
        i = int(rng.integers(0, len(seq) - model.block_size - 1))
        x = torch.from_numpy(seq[i:i + model.block_size])
        y = torch.from_numpy(seq[i + 1:i + model.block_size + 1])
        _, loss = model(x[None], y[None])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 150 == 0:
            print(f"[05] step {step+1:4d} | loss {loss.item():.3f}")
    ft_path = os.path.join(DATA_DIR, "ckpt_finetuned.pt")
    torch.save({"model": model.state_dict(),
                "config": {"vocab_size": model.wte.num_embeddings,
                           "n_embd": model.wte.embedding_dim,
                           "n_layer": len(model.blocks), "n_head": 4,
                           "block_size": model.block_size}}, ft_path)
    print(f"[05] saved -> {ft_path}")
    return model


def optional_transformers_note():
    """مسار HF اختياري: Trainer على نفس البيانات (معطّل بأمان)."""
    try:
        import transformers  # noqa: F401
        import datasets  # noqa: F401
        print("[05] transformers+datasets detected — you could fine-tune a")
        print("     GPT-2 with Trainer(tokenized pairs) exactly like the loop above.")
    except ImportError:
        print("[05] transformers/datasets not installed — hand-rolled loop used")
        print("     (this is the torch-only path; extras are optional).")


def main() -> None:
    torch.manual_seed(SEED)
    ap = argparse.ArgumentParser(description="Module 05: instruction fine-tuning")
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()

    optional_transformers_note()
    model = finetune(steps=args.steps)

    # مقارنة قبل/بعد: نفس الـ prompt مع النموذج المضبوط دقيقًا
    m01 = importlib.import_module("01_data_pipeline")
    meta = json.load(open(os.path.join(DATA_DIR, "meta.json"), encoding="utf-8"))
    stoi = meta["stoi"]
    q = "What did the keeper find?"
    prompt = f"### Instruction:\n{q}\n### Response:\n"
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]])
    out = model.generate(ids, 90, temperature=0.7, top_k=30)
    inv = {i: c for c, i in stoi.items()}
    text = "".join(inv[i] for i in out[0].tolist())
    print("\n[05] fine-tuned reply:")
    print("     " + text.replace("\n", " ⏎ "))


if __name__ == "__main__":
    main()
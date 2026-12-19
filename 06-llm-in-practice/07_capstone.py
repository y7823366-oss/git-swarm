# ─────────────────────────────────────────────────────────────────
# Module 07 — Capstone | المشروع الختامي
# سكربت واحد يربط كل شيء: فحص البيئة، بناء المدونة، تدريب
# النموذج (وضع quick افتراضيًا)، حفظ checkpoint، توليد نصوص،
# استعلام RAG واحد، ثم تقرير "Course complete 🎓".
# One script: env check -> train -> checkpoint -> sample -> RAG -> 🎓
# ─────────────────────────────────────────────────────────────────
import argparse
import importlib
import os
import platform
import textwrap
import time

import torch

SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def env_report() -> dict:
    """فحص البيئة: torch/numpy إجباريان، transformers/datasets اختياريان."""
    info = {"python": platform.python_version(), "os": platform.system(),
            "torch": torch.__version__, "numpy": __import__("numpy").__version__,
            "transformers": None, "datasets": None}
    for name in ("transformers", "datasets"):
        try:
            info[name] = __import__(name).__version__
        except ImportError:
            info[name] = "not installed (optional)"
    print("[capstone] environment:")
    for k, v in info.items():
        print(f"    {k:<14} {v}")
    return info


def stage_train() -> float:
    """مرحلة التدريب: مدونة + نموذج quick + checkpoint محفوظ."""
    m01 = importlib.import_module("01_data_pipeline")
    m02 = importlib.import_module("02_train_mini_llm")
    t0 = time.time()
    print("\n[capstone] stage 2/5: building corpus + training (quick)")
    if not os.path.exists(os.path.join(DATA_DIR, "meta.json")):
        m01.build_data(DATA_DIR)
    _, best = m02.train_model(data_dir=DATA_DIR, ckpt_path=m02.CKPT_PATH,
                              steps=400, n_embd=64, n_layer=2, log_every=200)
    print(f"[capstone] checkpoint -> {m02.CKPT_PATH} "
          f"({os.path.getsize(m02.CKPT_PATH)//1024} KB, {time.time()-t0:.1f}s)")
    return best


def stage_sample(model, tokenizer) -> str:
    """مرحلة التوليد: مقارنة سريعة بين greedy و nucleus."""
    m03 = importlib.import_module("03_sampling_strategies")
    ids = torch.tensor([[tokenizer.stoi.get(c, 0)
                         for c in "the winter moon "]])
    greedy = m03.sample_generate(model, ids, 60, temperature=0.0)
    nucleus = m03.sample_generate(model, ids, 60, temperature=0.8, top_p=0.92)
    dec = lambda o: "".join(tokenizer.itos[i] for i in o[0].tolist())  # noqa: E731
    print("\n[capstone] stage 4/5: sampling")
    print("    greedy :", dec(greedy).replace("\n", " ⏎ ")[:100])
    print("    top-p  :", dec(nucleus).replace("\n", " ⏎ ")[:100])
    return dec(nucleus)


def stage_rag(model, tokenizer) -> str:
    """مرحلة RAG: استرجاع TF-IDF + حشو الـ prompt + التوليد."""
    m06 = importlib.import_module("06_rag_from_scratch")
    print("\n[capstone] stage 5/5: one RAG query")
    q = "What did the keeper find beneath the lighthouse?"
    hits, _, _, answer = m06.run_rag_query(model, tokenizer, q, k=2)
    print(f"    Q: {q}")
    for rank, (chunk, score) in enumerate(hits):
        print(f"    retrieved #{rank+1} (cos {score:.3f}): {chunk[:70]}...")
    print("    A  :", (answer or "...").replace("\n", " ⏎ ")[:120])
    return answer


def main() -> None:
    torch.manual_seed(SEED)
    ap = argparse.ArgumentParser(description="Module 07: the capstone")
    ap.add_argument("--full", action="store_true",
                    help="more training steps (default: quick)")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 64)
    print("  CAPSTONE — zero to your own LLM, in one script")
    print("=" * 64)
    env_report()

    # المرحلة 1+2: التدريب (أو تحميل checkpoint موجود)
    m02 = importlib.import_module("02_train_mini_llm")
    if os.path.exists(m02.CKPT_PATH) and not args.full:
        print("\n[capstone] stage 2/5: existing checkpoint found -> loading")
        best = float("nan")
    else:
        best = stage_train()

    model, ckpt = m02.load_checkpoint(m02.CKPT_PATH)
    best = ckpt.get("val_loss", best)
    meta = __import__("json").load(open(os.path.join(DATA_DIR, "meta.json"),
                                        encoding="utf-8"))
    _itos = [None] * meta["vocab_size"]
    for ch, i in meta["stoi"].items():
        _itos[i] = ch

    class Tok:  # tokenizer خفيف
        stoi = meta["stoi"]
        itos = _itos

    tokenizer = Tok()
    sample_text = stage_sample(model, tokenizer)
    rag_answer = stage_rag(model, tokenizer)

    print("\n" + "=" * 64)
    print("  COURSE COMPLETE 🎓")
    print("=" * 64)
    rows = [
        ("modules",      "06-llm-in-practice (7 files + README)"),
        ("corpus",       "templates + classic sample (char-level)"),
        ("model",        f"{model.wte.embedding_dim}-dim, {len(model.blocks)} layers, "
                         f"{sum(p.numel() for p in model.parameters()):,} params"),
        ("best val loss", f"{best:.3f}" if best == best else "n/a"),
        ("checkpoint",   f"{m02.CKPT_PATH}"),
        ("sample",       (sample_text.replace(chr(10), " ")[:60] + "...")),
        ("RAG answer",   (rag_answer.replace(chr(10), " ")[:60] + "...") or "..."),
        ("wall time",    f"{time.time()-t0:.1f}s"),
    ]
    for k, v in rows:
        print(f"  {k:<14} {v}")
    print("\n  You went from print('hello') to a trained, sampled,")
    print("  fine-tuned, retrieval-augmented LLM of your own.")
    print("  You finished: zero → your own LLM. 🎓")


if __name__ == "__main__":
    main()
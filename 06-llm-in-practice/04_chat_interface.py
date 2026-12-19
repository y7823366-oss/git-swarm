# ─────────────────────────────────────────────────────────────────
# Module 06 / File 04 — Chat Interface | واجهة المحادثة
# حلقة REPL حوول النموذج المدرَّب: قالب prompt بأسلوب التعليمات،
# توليد مع sampling، وإدارة بسيطة لتاريخ المحادثة داخل الـ prompt.
# REPL chat loop: instruction template + history + sampling.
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

# قالب تعليمي بسيط (instruction-style chat template)
TEMPLATE = "### Instruction:\n{history}### Input:\n{user}\n### Response:\n"
STOP_MARKERS = ("### Response:", "### Instruction:")
MAX_HISTORY_TURNS = 4  # آخر N أدوار فقط حتى لا يتجاوز block_size


def build_prompt(history: list, user_msg: str) -> str:
    """رسم الـ prompt من تاريخ المحادثة + الرسالة الجديدة."""
    turns = history[-MAX_HISTORY_TURNS:]
    hist = "".join(f"### Input:\n{q}\n### Response:\n{a}\n" for q, a in turns)
    return TEMPLATE.format(history=hist, user=user_msg)


def render_with_stop(text: str) -> str:
    """أوقف النص عند أول marker نهاية للرد."""
    for m in STOP_MARKERS[1:]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


@torch.no_grad()
def chat_turn(model, tokenizer, history, user_msg, max_new_tokens=220,
              temperature=0.8, top_k=30, top_p=0.95) -> str:
    """شغّل دورة توليد واحدة: prompt -> model.generate -> نص الرد."""
    prompt = build_prompt(history, user_msg)
    ids = [tokenizer.stoi.get(c, 0) for c in prompt]
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    generated = tokenizer.decode(out[0].tolist())[len(prompt):]
    generated = generated.split("### Instruction:")[0]
    return render_with_stop(generated)


def main() -> None:
    torch.manual_seed(SEED)
    ap = argparse.ArgumentParser(description="Module 04: chat REPL")
    ap.add_argument("--demo", action="store_true", help="scripted conversation")
    ap.add_argument("--tokens", type=int, default=220)
    args = ap.parse_args()

    m02 = importlib.import_module("02_train_mini_llm")
    if not os.path.exists(m02.CKPT_PATH):  # درّب عند الحاجة
        m03 = importlib.import_module("03_sampling_strategies")
        m03.ensure_checkpoint()
    model, _ = m02.load_checkpoint(m02.CKPT_PATH)

    class Tok:  # صغير: نعيد استخدام stoi/decode من meta
        def __init__(self, meta_path):
            meta = json.load(open(meta_path, encoding="utf-8"))
            self.stoi = meta["stoi"]
            self.itos = [None] * meta["vocab_size"]
            for ch, i in self.stoi.items():
                self.itos[i] = ch

        def decode(self, ids):
            return "".join(self.itos[i] for i in ids)

    tokenizer = Tok(os.path.join(DATA_DIR, "meta.json"))
    history: list = []

    print("=" * 60)
    print(" Mini-LLM Chat  |  /quit خروج  |  /undo تراجع  |  /history")
    print("=" * 60)

    def one_turn(user_msg: str):
        reply = chat_turn(model, tokenizer, history, user_msg,
                          max_new_tokens=args.tokens)
        history.append((user_msg, reply))
        print("\n  Assistant:")
        for line in textwrap.wrap(reply.replace("\n", " ⏎ ") or "...", 66):
            print("  " + line)

    if args.demo:  # محادثة مكتوبة للتجربة غير التفاعلية
        for msg in ["the traveller ", "tell me about the winter moon",
                    "/undo", "an old keeper "]:
            if msg == "/undo":
                if history:
                    history.pop()
                    print("  (history popped)")
                continue
            one_turn(msg)
        print(f"\n[demo] conversation finished ({len(history)} turns kept)")
        return

    while True:  # حلقة REPL الأساسية
        try:
            user = input("\n  You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/undo":
            if history:
                history.pop()
            continue
        if user == "/history":
            for i, (q, a) in enumerate(history):
                print(f"  {i}: {q[:50]}... -> {a[:50]}...")
            continue
        one_turn(user)
    print(f"Bye — {len(history)} turns in history.")


if __name__ == "__main__":
    main()
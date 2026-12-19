# ─────────────────────────────────────────────────────────────────
# Module 06 / File 06 — RAG From Scratch | توليد معزّز بالاسترجاع
# مدونة مستندات صغيرة مضمّنة، استرجاع TF-IDF بـ n-grams حرفية
# عبر numpy، ثم نحشي top-k chunks في الـ prompt، ونولد جوابًا
# بالنموذج المصغّر — RAG كامل بدون أي vector DB.
# TF-IDF char n-gram retrieval + prompt stuffing + generation.
# ─────────────────────────────────────────────────────────────────
import argparse
import importlib
import os
import re
import textwrap

import numpy as np
import torch

SEED = 0
NGRAM = 3  # حجم الـ n-gram الحرفي

DOCUMENTS = {
    "keepers_log": (
        "The Keeper's Log.\n"
        "Every winter the keeper of the lighthouse climbed the spiral stairs "
        "with a lamp and a notebook. One stormy night he found a brass key "
        "beneath the lighthouse door, half buried in wet sand. He kept the "
        "key in his notebook, and wrote: some doors open only once a year. "
        "The traveller had told him the key belonged to the old bridge tollhouse."
    ),
    "rivers_bridges": (
        "Rivers and Bridges.\n"
        "The river moved slowly through the fields, carrying the last light of "
        "autumn toward the sea. Outside the town stood an old stone bridge "
        "where travellers first met the keeper, years before the letter came. "
        "A tollhouse stood beside the bridge, its door locked since the winter "
        "of the quiet bell, and its key was said to be lost with the river."
    ),
    "ashford_library": (
        "The Library of Ashford.\n"
        "The librarian collected forgotten letters in the back room of the "
        "library, between the pages of half-remembered books. She wrote that "
        "every letter told a story that waited for its reader. On the shelf "
        "marked TOLLROAD lay a single envelope, addressed in a traveller's "
        "hand, with a winter postmark and no name inside."
    ),
    "harvest_fair": (
        "The Harvest Fair.\n"
        "Each autumn the village held a fair near the old garden, and a distant "
        "bell rang once across the water at dusk. The keeper sold maps of the "
        "valley there, and the librarian sold songs. A wandering poet sold "
        "nothing, but told the story of the brass key until the lanterns "
        "guttered and the hush before rain came over the hills."
    ),
}

ANSWER_HINT = "brass key"  # للتحقق في نهاية السكربت


def chunk_doc(text: str, max_len: int = 180) -> list:
    """تقسيم المستند إلى chunks بجمل متقاربة."""
    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > max_len:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def char_ngrams(s: str, n: int = NGRAM) -> list:
    s = re.sub(r"\s+", " ", s.lower())
    return [s[i:i + n] for i in range(max(0, len(s) - n + 1))]


def tfidf_index(chunks: list) -> tuple:
    """فهرس TF-IDF بسيط بنumpy: متجه لكل chunk عبر مفردات الـ n-grams."""
    grams = sorted({g for c in chunks for g in set(char_ngrams(c))})
    gi = {g: i for i, g in enumerate(grams)}
    df = np.zeros(len(grams))
    for c in chunks:
        for g in set(char_ngrams(c)):
            df[gi[g]] += 1
    idf = np.log((1 + len(chunks)) / (1 + df)) + 1.0
    vecs = np.zeros((len(chunks), len(grams)))
    for r, c in enumerate(chunks):
        gs = char_ngrams(c)
        for g in gs:
            vecs[r, gi[g]] += 1.0 / len(gs)  # TF
    vecs *= idf
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return vecs / norms, gi


def retrieve(query: str, chunks: list, unit_vecs: np.ndarray, gi: dict,
             k: int = 2) -> list:
    """أفضل k chunks بتشابه جيب التمام (cosine similarity)."""
    q = np.zeros(len(gi))
    gs = char_ngrams(query)
    for g in gs:
        if g in gi:
            q[gi[g]] += 1.0 / len(gs)
    q = q / (np.linalg.norm(q) + 1e-9)
    scores = unit_vecs @ q
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]


def run_rag_query(model, tokenizer, question: str, k: int = 2,
                  max_new: int = 140) -> tuple:
    """خط RAG الكامل: retrieve → stuff → generate."""
    chunks, owner = [], []
    for name, doc in DOCUMENTS.items():
        for c in chunk_doc(doc):
            chunks.append(c)
            owner.append(name)
    unit_vecs, gi = tfidf_index(chunks)
    hits = retrieve(question, chunks, unit_vecs, gi, k=k)
    context = "\n---\n".join(h[0] for h in hits)
    prompt = (f"### Context:\n{context}\n### Question:\n{question}\n"
              f"### Answer:\n")
    ids = torch.tensor([[tokenizer.stoi.get(c, 0) for c in prompt]])
    out = model.generate(ids, max_new, temperature=0.7, top_k=30)
    answer = "".join(tokenizer.itos[i] for i in out[0].tolist())[len(prompt):]
    return hits, owner, prompt, answer.strip()


def main() -> None:
    torch.manual_seed(SEED)
    ap = argparse.ArgumentParser(description="Module 06: RAG from scratch")
    ap.add_argument("--question", type=str,
                    default="What did the keeper find beneath the lighthouse?")
    ap.add_argument("--k", type=int, default=2)
    args = ap.parse_args()

    # جهّز النموذج (استفد من دالة ensure في الوحدة 03)
    m03 = importlib.import_module("03_sampling_strategies")
    model, _ = m03.ensure_checkpoint()
    import json
    meta = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "data", "meta.json"), encoding="utf-8"))
    class Tok:
        stoi, itos = meta["stoi"], [None] * meta["vocab_size"]
        for _c, _i in meta["stoi"].items():
            itos[_i] = _c
    tokenizer = Tok()

    hits, owner, prompt, answer = run_rag_query(model, tokenizer, args.question, args.k)
    print("=" * 64)
    print(" RAG FROM SCRATCH — no vector DB in sight")
    print("=" * 64)
    print(f"\nQ: {args.question}\n")
    for rank, (chunk, score) in enumerate(hits):
        print(f"  Retrieved #{rank+1} (cosine {score:.3f}):")
        for line in textwrap.wrap(chunk, 68):
            print(f"    {line}")
    print("\n  Answer (generated with the mini model):")
    for line in textwrap.wrap(answer.replace("\n", " ⏎ ") or "...", 68):
        print(f"    {line}")
    print(f"\n[06] answer contains '{ANSWER_HINT}': {ANSWER_HINT.lower() in answer.lower()}")


if __name__ == "__main__":
    main()
# Module 06 — LLM in Practice | نموذج لغوي صغير من الصفر إلى النهاية

> **الوحدة الختامية:** ندرّب نموذجًا لغويًا مصغّرًا حقيقيًا端到 end-to-end:
> بيانات → تدريب → توليد نصوص → استراتيجيات sampling → محادثة → fine-tuning →
> RAG من الصفر → ومشروع التخرج. كل الملفات تعمل على CPU وبذور ثابتة (`seed=0`).
>
> **English:** the capstone module — build a tiny real LLM end-to-end on CPU:
> data pipeline, trainer, sampling strategies, chat REPL, instruction
> fine-tuning, RAG from scratch, and a final capstone script.

## Study order | ترتيب الدراسة

| # | File | What it does |
|---|------|--------------|
| 1 | `01_data_pipeline.py` | Builds a synthetic literary corpus (templates + an embedded classic-style sample), char tokenizer, train/val splits, torch `Dataset`/`DataLoader`. |
| 2 | `02_train_mini_llm.py` | The trainer: compact GPT (self-attention + MLP), Adam, cosine LR schedule, val loss, `torch.save` checkpoints. |
| 3 | `03_sampling_strategies.py` | Greedy / temperature / top-k / top-p sampling by hand, side-by-side comparison. |
| 4 | `04_chat_interface.py` | REPL chat loop with an instruction template and conversation history. |
| 5 | `05_finetuning_intro.py` | Instruction fine-tuning: hand-rolled loop (torch only) + optional transformers path. |
| 6 | `06_rag_from_scratch.py` | RAG without vector DBs: char n-gram TF-IDF retrieval in numpy → prompt stuffing → generation. |
| 7 | `07_capstone.py` | One script: env check → train (quick) → checkpoint → sample → RAG query → 🎓 report. |

## Install | التثبيت

```bash
pip install torch numpy
```

Optional extras (module 05 can use them, both are guarded by `try/except`):

```bash
pip install transformers datasets
```

## Run | التشغيل

```bash
python 01_data_pipeline.py            # build corpus + data/ files
python 02_train_mini_llm.py --quick   # fast train (~1 min)
python 03_sampling_strategies.py      # compare sampling strategies
python 04_chat_interface.py --demo    # chat REPL (or --demo for scripted)
python 05_finetuning_intro.py         # instruction fine-tuning
python 06_rag_from_scratch.py         # end-to-end RAG
python 07_capstone.py                 # the capstone — everything, once
```

Heavy scripts re-use `data/` artifacts when present and have small
defaults or a `--quick` flag so everything finishes in a few minutes on CPU.

## You finished: zero → your own LLM 🎓

From `print("hello")` in Module 00 to a trained, sampled, fine-tuned,
retrieval-augmented language model of your own. **Course complete.**
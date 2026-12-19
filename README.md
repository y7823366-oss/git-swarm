# 🐝 git-swarm — Python Course: Zero → Your Own LLM

> دورة بايثون كاملة من الصفر حتى بناء نموذج لغوي (LLM) بنفسك — بأفضل المكتبات فقط، و56 ملفاً تعليمياً **كلها مُختبَرة وتعمل**.

## 🇸🇦 بالعربية

### كيف تدرس هذه الدورة؟

1. **ركّب بايثون 3.11+** ثم: `pip install -r requirements.txt`
2. ابدأ من `01-python-basics` ورتّب الملفات بأرقامها — كل ملف سكربت مستقل: `python 01_hello_world.py`
3. في نهاية كل ملف قسم **🏋️ EXERCISES** — حلّ التمارين قبل الانتقال.
4. في نهاية كل موديول **mini project** يجمع كل ما تعلمته.
5. المسار كامل: أساسيات → احترافي → numpy/pandas → رياضيات + neural nets من الصفر → **Transformer كامل بـ PyTorch** → تدريب LLM خاص بك + fine-tuning + RAG.

### خريطة المسار

| # | الموديول | المحتوى | المتطلبات |
|---|----------|---------|-----------|
| 1 | `01-python-basics` | المتغيرات، الشروط، الحلقات، الدوال، comprehensions، الأخطاء + mini project | Python فقط |
| 2 | `02-intermediate-python` | OOP، dataclasses، generators، decorators، typing، asyncio، pytest + mini project | موديول 1 |
| 3 | `03-scientific-stack` | numpy، pandas، matplotlib، scikit-learn + مشروع تحليل بيانات كامل | موديول 2 |
| 4 | `04-math-and-neural-nets` | الجبر الخطي، التفاضل، الاحتمالات، انحدار/لوجستي من الصفر، neural net بـ numpy، **autograd مكتوب بيدك** | numpy |
| 5 | `05-transformers-from-scratch` | tokenization + BPE، embeddings، attention بيدك، **Transformer/GPT كامل بـ PyTorch** | torch |
| 6 | `06-llm-in-practice` | data pipeline، **تدريب mini-LLM**، sampling (temp/top-k/top-p)، chat، fine-tuning، **RAG**، capstone | torch |

### المتطلبات

```bash
pip install -r requirements.txt
```

كل الملفات تعمل على CPU — لا تحتاج GPU. الموديولات 01-02 بدون أي مكتبات خارجية.

---

## English

A complete Python course from absolute zero to training your own LLM, in 6 modules and 56 runnable files — every single one tested.

1. Install Python 3.11+ → `pip install -r requirements.txt`
2. Work through `01-python-basics` in numeric order — every file is standalone: `python 01_hello_world.py`
3. Each file ends with **🏋️ EXERCISES**; each module ends with a **mini project**.
4. Path: basics → OOP & testing → numpy/pandas/sklearn → math + neural nets from scratch (incl. a hand-written autograd) → full Transformer in PyTorch → train a mini-LLM, fine-tune it, and build RAG on top.

**Zero → your own LLM. 🎓**

## Repo structure

```
01-python-basics/        12 lessons + mini project (stdlib only)
02-intermediate-python/  13 lessons + mini project (stdlib + pytest)
03-scientific-stack/     numpy/ pandas/ matplotlib/ sklearn/ + data project
04-math-and-neural-nets/ math for ML + nets from scratch in numpy
05-transformers-from-scratch/  tokenizer → attention → full GPT (torch)
06-llm-in-practice/      train · sample · chat · fine-tune · RAG · capstone
```

Made with 🐝 by the swarm.
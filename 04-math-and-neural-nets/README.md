# MODULE 04 — Math & Neural Nets (من الصفر، بـ numpy فقط)

## الرياضيات خلف الآلات — The Math Behind the Machines

<!-- شرح بالعربي -->
> هذا أصعب موديول في الدورة — وهو أهمها. في الموديولات السابقة تعلمت **Python
> العلمي** (numpy, matplotlib). هنا نحوّل هذه الأدوات إلى **لغة الشبكات العصبية**:
> كل ملف يبني لبنة فوق التي قبله، والهدف النهائي أن تكتب **محرك autograd صغيرك
> الخاص** قبل أن تفتح PyTorch في الموديول 05. القاعدة الذهبية: **ممنوع torch** —
> numpy فقط، وكل معادلة تُحسب يدويًا حتى تراها بوضوح تحت الغطاء.

**English (short):** This module bridges scientific Python into deep learning.
Matrices, gradients, probabilities, then two full models (linear + logistic
regression), a hand-written backprop network, and finally a tiny reverse-mode
autograd engine — the exact idea PyTorch is built on. No torch yet; numpy only.

## Study Order — ترتيب الدراسة

| # | File | Teaches (يعلّم) |
|---|------|-----------------|
| 1 | `01_linear_algebra_refresher.py` | Vectors, matrices, dot product, matmul — and where each one lives inside an LLM |
| 2 | `02_calculus_for_ml.py` | Numerical derivatives, the gradient, chain rule (verified numerically), steepest change |
| 3 | `03_probability_and_info.py` | Normal distribution, softmax by hand, entropy, cross-entropy loss from scratch |
| 4 | `04_linear_regression_scratch.py` | Full linear regression: model + MSE + gradient descent, verified vs sklearn |
| 5 | `05_logistic_regression_scratch.py` | Sigmoid, cross-entropy, training loop, accuracy on 2-class synthetic data |
| 6 | `06_neural_network_scratch.py` | Feedforward net in pure numpy: layers, ReLU, hand-written backprop on XOR + circles |
| 7 | `07_autograd_concept.py` | A tiny reverse-mode autograd engine — "this is what PyTorch does" |

## Install — التثبيت

```bash
# numpy فقط (ومكتبة اختيارية للتحقق مقابل sklearn في الملفين 04 و 05)
pip install numpy
pip install scikit-learn   # optional — للتحقق فقط، ليست شرطًا للفهم
```

## How to Run — طريقة التشغيل

كل ملف مستقل تمامًا (standalone) ويحتوي على `main()`:

```bash
python 04-math-and-neural-nets/01_linear_algebra_refresher.py
python 04-math-and-neural-nets/07_autograd_concept.py
```

تشغّل الملف، تقرأ الطباعة (الطباعة هنا شرح herself — كل رقم مطبوع هو جملة في
الدرس)، ثم تحل تمارين **🏋️ EXERCISES** في نهاية كل ملف.

## Prerequisites — المتطلبات السابقة

- Module 01–03: Python, numpy basics (shapes, indexing, broadcasting).
- High-school math is enough; كل اشتقاق أعلى يشرح نفسه عدديًا داخل الملف.

## The Big Picture — الصورة الكبيرة

```
linear algebra ──> كل البيانات في الشبكات هي مصفوفات
calculus ────────> التعلّم = تحريك المعاملات عكس الـ gradient
probability ─────> الخرج = توزيع، والخسارة = cross-entropy
─────────────────────────────────────────────────────
regression x2 ───> دورة التدريب كاملة بأبسط نموذجين
neural net ──────> backprop يدوي = سلسلة قواعد السلسلة
autograd ────────> نفس الفكرة… ينفذها الحاسوب عنك  ← ثم PyTorch 🚀
```

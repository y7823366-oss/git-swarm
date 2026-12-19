"""
03 — Probability & Information: distributions, softmax, entropy, cross-entropy.
# الرياضيات: الشبكة العصبية تنتج أرقامًا خامًا (logits)، واللاحتمالات
# تحويلها يكون بـ softmax. ولقياس 'كم أخطأت' نستخدم cross-entropy.
# هنا نبني التوزيعين (normal, softmax) يدويًا، ونحسب entropies وخسائر
# خالية من أي مكتبة — كما سيطلبها PyTorch حرفيًا في الموديول 05.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# 1) The normal distribution — التوزيع الطبيعي (Gaussian)
# --------------------------------------------------------------------------
# منحنى الجرس: معناه أن قيم المعاملات والأوزان تتركز حول المتوسط.
# لهذا نهيّئ أوزان networks حول صفر: البداية في 'المنطقة المعتادة'.

def demo_normal():
    section("1) NORMAL DISTRIBUTION")

    rng = np.random.RandomState(42)
    samples = rng.normal(loc=2.0, scale=0.5, size=100_000)

    mean, std = samples.mean(), samples.std()
    print(f"sampled mean = {mean:.4f} (true 2.0)")
    print(f"sampled std  = {std:.4f} (true 0.5)")

    # 68-95-99.7 rule: كم عينة تقع داخل ±1σ و ±2σ؟
    for k in (1, 2, 3):
        frac = np.mean(np.abs(samples - 2.0) <= k * 0.5)
        print(f"within {k}σ: {frac:.3f}   (theory: 0.683 / 0.954 / 0.997)")

    # text histogram — الرسم بالطباعة، بلا matplotlib
    hist, edges = np.histogram(samples, bins=20)
    for h, e in zip(hist, edges[:-1]):
        print(f"{e:5.2f} | {'#' * (h // 400)}")


# --------------------------------------------------------------------------
# 2) Softmax by hand — تحويل logits إلى احتمالات
# --------------------------------------------------------------------------
# softmax(z_i) = exp(z_i) / sum(exp(z_j))
# المشكلة العددية: exp(1000) يفجّر float64 → نطرح الـ max قبل exp.
# هذا 'التحسين العددي' موجود في كل مكتبة تقريبًا لسبب واحد.

def softmax(z):
    """Numerically stable softmax over the last axis."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))   # subtract max: stability
    return e / e.sum(axis=-1, keepdims=True)


def demo_softmax():
    section("2) SOFTMAX BY HAND")

    logits = np.array([2.0, 1.0, 0.1])       # output of the last network layer
    probs = softmax(logits)
    print("logits   =", logits)
    print("probs    =", np.round(probs, 4), " sum =", probs.sum())
    print("argmax preserved? ", np.argmax(probs) == np.argmax(logits),
          " <- softmax keeps ordering, only squashes to probabilities")

    # stability demo: without max-subtraction, exp overflows
    big = np.array([1000.0, 1000.0, 999.0])
    raw = np.exp(big)                          # inf!
    print("\nnaive exp(1000) =", raw[:1], "  <- overflow")
    print("stable softmax  =", np.round(softmax(big), 4))

    # temperature: مقسّمة على T — T صغير = حاد، T كبير = منتشر.
    # نفس الفكرة في توليد نصوص LLM (sampling temperature).
    for T in (0.5, 1.0, 2.0):
        print(f"T={T}: {np.round(softmax(logits / T), 3)}")


# --------------------------------------------------------------------------
# 3) Entropy — الإنتروبيا: مقدار 'الدهشة' المتوسطة
# --------------------------------------------------------------------------
# H(p) = -sum p log p. توزيع يقيني → H=0. توزيع منتظم → H أقصى.
# في التدريب: entropy تنبهك لو softmax 'مسطّح' (النموذج محتار)
# أو 'ميت' (كل الاحتمالات صفر/واحد مبكرًا — فيمشي التعلم).

def entropy(p):
    """Shannon entropy in nats (natural log)."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                      # 0*log0 := 0 (limit)
    return float(-np.sum(p * np.log(p)))


def demo_entropy():
    section("3) ENTROPY")

    confident = np.array([0.98, 0.01, 0.01])
    uniform   = np.array([1/3, 1/3, 1/3])
    print("H(confident) =", round(entropy(confident), 4), " <- almost no surprise")
    print("H(uniform)   =", round(entropy(uniform), 4),  " <- max = log(3) =",
          round(np.log(3), 4))

    # entropy along training: how confident does the model become?
    rng = np.random.RandomState(0)
    logits = rng.randn(3, 3)          # 3 examples, 3 classes — random init
    print("random-init predictions:", np.round(softmax(logits)[:1], 3))
    print("their H =", round(entropy(softmax(logits)[0]), 3),
          " <- high: model is guessing (normal at init)")


# --------------------------------------------------------------------------
# 4) Cross-entropy loss — الخسارة التي تدرّب كل تصنيف
# --------------------------------------------------------------------------
# CE(p, q) = -sum q * log(p)   حيث q = الحقيقة (one-hot)، p = توقعنا.
# لو الحقيقة class 2: الخسارة = -log(p_2) فقط.
# p_2 → 1 ⇒ خسارة → 0. p_2 → 0 ⇒ خسارة → ∞: عقاب لوغي!

def cross_entropy(probs, one_hot):
    """CE loss averaged over a batch of rows."""
    return float(-np.sum(one_hot * np.log(probs + 1e-12)) / len(one_hot))


def demo_cross_entropy():
    section("4) CROSS-ENTROPY BY HAND")

    logits = np.array([[2.0, 0.5, -1.0],
                       [0.0, 0.2,  1.5]])
    labels = np.array([0, 2])                      # true class per row
    one_hot = np.zeros_like(logits)
    one_hot[np.arange(len(labels)), labels] = 1.0  # scatter 1s

    probs = softmax(logits)
    print("probs row0 =", np.round(probs[0], 4))
    print("probs row1 =", np.round(probs[1], 4))

    # loss per example by hand: -log(p_true)
    per_ex = -np.log(probs[np.arange(len(labels)), labels])
    print("per-example -log(p_true) =", np.round(per_ex, 4))
    print("mean CE  =", round(cross_entropy(probs, one_hot), 4))

    # sanity: perfect prediction vs confident-wrong prediction
    print("CE(p=0.99 on truth) =", round(-np.log(0.99), 4))
    print("CE(p=0.01 on truth) =", round(-np.log(0.01), 4), " <- confident mistake hurts")

    # cross-entropy + softmax together = loss used by EVERY classifier
    # (files 05, 06 and torch.nn.CrossEntropyLoss in module 05)
    print("\nsoftmax + CE = the loss PyTorch uses for classification. Remember this pair.")


def main():
    demo_normal()
    demo_softmax()
    demo_entropy()
    demo_cross_entropy()
    print("\nDone. logits -> softmax -> -log(p_true): that whole pipeline is 'a classifier'.\n")


# 🏋️ EXERCISES
# 1) اكتب softmax ثنائي الحالة (2 logits) وتحقق أنها تعطي
#    [s, 1-s] حيث s = sigmoid(z) من الملف القادم 05.
# 2) أثبت أن softmax(z + c) = softmax(z) لأي ثابت c (invariance).
# 3) احسب entropy لتوزيع 4-فئات منتظم و تحقق أنها تساوي log(4).
# 4) غيّر logits تدريجيًا من [2,0,0] إلى [20,0,0] واطبع entropy والـ CE:
#    اشرح الرقمين حين يصبح النموذج 'متأكدًا ومرتacبا'.
# 5) نفّذ cross_entropy يقبل logits مباشرة (log-softmax trick) بدل probs،
#    وقارن الدقة العددية في حالة logits كبيرة مثل [50, 49, 0].

if __name__ == "__main__":
    main()
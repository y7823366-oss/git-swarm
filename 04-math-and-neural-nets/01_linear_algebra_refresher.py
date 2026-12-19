"""
01 — Linear Algebra Refresher: vectors, matrices, dot product, shapes.
# الرياضيات: المتجهات والمصفوفات وضرب المصفوفات — اللغة الأم للشبكات العصبية.
# كل مفهوم هنا يظهر حرفيًا داخل LLM: الـ embedding متجه، وطبقة الشبكة
# كلها = متجه × مصفوفة + انحراف (dot + bias). لو أتقنت هذا الملف،
# ستقرأ أي معادلة شبكة عصبية وتعرف أبعاد كل رقم فيها.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# 1) Vectors — المتجهات
# --------------------------------------------------------------------------
# متجه = قائمة أرقام. في LLM: كل token يصبح متجهًا (مثلاً 768 أو 4096 رقمًا).
# هذا المتجه يسمى "embedding" — المعنى كله مكوّم في أرقام.

def demo_vectors():
    section("1) VECTORS — المتجهات")

    word_embeddings = {           # مثال مصغّر: 4 أبعاد لكل كلمة
        "king":  np.array([0.80, 0.10, 0.90, 0.20]),
        "queen": np.array([0.78, 0.85, 0.92, 0.22]),
        "apple": np.array([0.10, 0.80, 0.15, 0.90]),
    }
    king, queen, apple = (word_embeddings[k] for k in ("king", "queen", "apple"))

    print("king      =", king)
    print("queen     =", queen)

    # addition: جمع متجهات = دمج إشارات (يظهر في residual connections)
    # في LLM: x + attention(x) + FFN(x) — كل طبقة تضيف متجهًا للمتجه.
    print("\nking + queen =", king + queen)

    # scalar multiplication: تحجيم الإشارة كلها (يظهر في scaling داخل attention)
    print("2 * king    =", 2 * king)

    # norm: طول المتجه — مقياس 'قوة' الإشارة.
    # يظهر في LayerNorm و في clipping أثناء التدريب.
    norm_king = np.linalg.norm(king)
    print("||king||    =", round(norm_king, 4), " <- length; normalized in LayerNorm")

    # cosine similarity: الزاوية بين متجهين = هل المعنى متقارب؟
    # king vs queen متقاربان语义ًا، king vs apple أقل.
    cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print("cos(king, queen) =", round(cos(king, queen), 3), " <- similar meaning")
    print("cos(king, apple) =", round(cos(king, apple), 3), " <- different meaning")


# --------------------------------------------------------------------------
# 2) Matrices — المصفوفات والأبعاد (shapes)
# --------------------------------------------------------------------------
# مصفوفة = جدول أرقام. قاعدة الأبعاد أهم قاعدة في هذا الموديول كله:
#   (m, n) @ (n, p) -> (m, p)   — الأبعاد الداخلية يجب أن تتفق.

def demo_matrices():
    section("2) MATRICES & SHAPES — المصفوفات")

    batch = np.random.RandomState(0).randn(3, 4)   # 3 tokens, 4 features
    W     = np.random.RandomState(1).randn(4, 2)   # weight matrix: 4 in, 2 out

    print("batch.shape =", batch.shape, " <- (n_samples, n_features)")
    print("W.shape     =", W.shape,     " <- (n_features, n_out)")
    print("W.T.shape   =", W.T.shape,   " <- transpose swaps axes")

    # طبقة عصبية كاملة: out = batch @ W + b
    b = np.zeros(2)
    out = batch @ W + b
    print("\n(batch @ W + b).shape =", out.shape, " <- (3, 4) @ (4, 2) -> (3, 2)")
    # في LLM: هذه بالضبط عملية FFN داخل كل block — مرة 4096->16384 ومرة للعكس.

    # broadcasting: المتجه b (2,) يُبثّ لكل صفوف الـ (3, 2) —
    # هو نفس الـ bias الذي تضيفه كل طبقة linear في النموذج.
    print("bias b =", b, " broadcast row-wise over every token")


# --------------------------------------------------------------------------
# 3) Dot Product — الضرب النقطي: العملية الأم في التعلم الآلي
# --------------------------------------------------------------------------
# a @ b = مجموع ضرب العناصر المتقابلة. المعنى: 'مدى توافق' متجهين.
# في attention: q @ k يقيس كم يتطابق كل query مع كل key → درجات الانتباه.

def demo_dot_product():
    section("3) DOT PRODUCT — الضرب النقطي")

    q = np.array([1.0, 0.5, 0.0, 1.0])   # query
    k1 = np.array([1.0, 0.4, 0.1, 0.9])  # key of token 'king'
    k2 = np.array([0.0, 0.5, 1.0, 0.1])  # key of token 'apple'

    print("q @ k1 =", round(q @ k1, 3), " <- high match: attend to 'king'")
    print("q @ k2 =", round(q @ k2, 3), " <- low match: ignore 'apple'")

    # كل الـ attention في سطر واحد: scores = Q @ K.T  -> (n_tokens, n_tokens)
    K = np.stack([k1, k2])                     # (2 tokens, 4 dims)
    scores = q @ K.T                           # (4,) @ (4, 2) -> (2,)
    weights = np.exp(scores) / np.exp(scores).sum()   # softmax (file 03)
    print("scores =", scores)
    print("softmax weights =", weights, " <- هذا هو 'انتباه' النموذج لكلمة واحدة")


# --------------------------------------------------------------------------
# 4) Matmul as THE core operation — المصفوفات = تحويلات هندسية
# --------------------------------------------------------------------------
# ضرب مصفوفة في متجه = تدوير/تمدد/إسقاط فضاء المتجه. كل طبقة شبكة
# هي "تحويل خطي" يعيد ترتيب الفضاء حتى تصبح الأجزاء قابلة للفصل.

def demo_matmul_as_transformation():
    section("4) MATMUL AS TRANSFORMATION")

    rng = np.random.RandomState(7)
    points = rng.randn(5, 2)                  # 5 نقاط في مستوى
    rotation = np.array([[np.cos(0.5), -np.sin(0.5)],
                         [np.sin(0.5),  np.cos(0.5)]])   # دوران 0.5 rad

    rotated = points @ rotation.T             # note the .T — shape bookkeeping!
    print("points.shape   =", points.shape, "  (5 points, x-y plane)")
    print("rotated.shape  =", rotated.shape)
    print("point[0] :", np.round(points[0], 3), "->", np.round(rotated[0], 3))
    print("lengths preserved? ",
          np.allclose(np.linalg.norm(points, axis=1),
                      np.linalg.norm(rotated, axis=1)), " <- rotation keeps norms")

    # a 'bad' matrix: يسقط البعدين إلى خط (rank deficient) —
    # مثل embedding رديء يضيع المعلومة.
    bad = np.array([[1.0, 0.0], [1.0, 0.0]])
    print("\nrank-deficient matrix squashes 2D -> 1D line:",
          np.round(points @ bad.T, 3)[0])


def main():
    demo_vectors()
    demo_matrices()
    demo_dot_product()
    demo_matmul_as_transformation()
    print("\nDone. Shapes are meaning — read them like sentences.\n")


# 🏋️ EXERCISES
# 1) اكتب دالة cosine_similarity(a, b) بدون @ (استخدم np.sum(a * b))
#    وتحقق أنها تطابق النسخة الحالية.
# 2) ابنِ embedding لكلمات ["king","queen","man","woman"] بحيث أن
#    (king - man + woman) يكون أقرب متجهًا لـ queen من الباقي.
# 3) ولّد W من الشكل (d, h) و batch (b, d) ثم أثبت أن
#    (batch @ W).shape == (b, h) لكل قياس عشوائي تختبره (اكتب loop).
# 4) نفّذ attention مصغّرًا: Q,K,V من shape (n, d)، و return
#    softmax(Q @ K.T / sqrt(d)) @ V — استخدم الملف 03 مستقبلاً للـ softmax،
#    أو اكتبه هنا بسطرين.
# 5) أثبت أن مصفوفة rotation تحفظ الطول: ||x R|| = ||x|| لثلاث زوايا عشوائية.

if __name__ == "__main__":
    main()
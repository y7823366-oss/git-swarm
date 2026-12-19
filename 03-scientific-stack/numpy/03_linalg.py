# ============================================================
# NUMPY 03 — LINEAR ALGEBRA  « THIS IS THE MATH OF LLMS »
# ============================================================
# ضرب المصفوفات وdot: قلب كل طبقة في الشبكة العصبية.
# المعكوس، النورمات (أطالة المتجهات)، والقيم الذاتية.
# عندما تحمي attention أن W_q و W_k تضربان بعضهما —
# فأنت تحرفياً تنفيذ لهذا الدرس بالضبط.
# ============================================================
import numpy as np


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def matrix_multiply() -> None:
    section("1. MATRIX MULTIPLY | ضرب المصفوفات")

    A = np.array([[1, 2],
                  [3, 4]])          # (2, 2)
    B = np.array([[5, 6],
                  [7, 8]])          # (2, 2)

    print("A @ B =\n", A @ B)       # الطريقة الحديثة
    print("np.dot(A, B) =\n", np.dot(A, B))  # نفس النتيجة
    # قاعدة الأشكال: (m, k) @ (k, n) -> (m, n) — الأوسط يجب أن يتطابق

    # طبقة Linear: (batch, in) @ (in, out) + bias
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 3))     # 4 أمثلة، 3 ميزات
    W = rng.normal(size=(3, 5))     # أوزان: 3 -> 5
    b = np.zeros(5)
    layer_out = x @ W + b           # (4, 5) — هذه حرفياً خطوة forward
    print("forward pass shape:", layer_out.shape)

    # transpose: تبديل الصفوف بالأعمدة
    print("A.T =\n", A.T)
    print("v @ v (dot 1D) =", np.array([1, 2, 3]) @ np.array([4, 5, 6]))


def norms_and_distances() -> None:
    section("2. NORMS | النورمات (الأطوال)")

    v = np.array([3.0, 4.0])        # مثلث 3-4-5
    print("||v||  (L2 norm) =", np.linalg.norm(v))
    print("||v||₁ (L1)       =", np.linalg.norm(v, ord=1))
    print("||v||∞ (L-inf)    =", np.linalg.norm(v, ord=np.inf))

    # Cosine similarity: مقياس التشابه في embeddings النصوص!
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 4.0, 6.0])
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print("cosine(a, b) =", round(cos, 6), "(1.0 = نفس الاتجاه)")

    # distance بين نقطتين
    p1 = np.array([0.0, 0.0])
    p2 = np.array([3.0, 4.0])
    print("distance =", np.linalg.norm(p2 - p1))


def inverse_and_solve() -> None:
    section("3. INVERSE & SOLVE | المعكوس والحل")

    A = np.array([[4.0, 7.0],
                  [2.0, 6.0]])
    A_inv = np.linalg.inv(A)
    print("A =\n", A)
    print("A⁻¹ =\n", A_inv.round(4))
    print("A @ A⁻¹ =\n", (A @ A_inv).round(6), "≈ identity")

    # حل Ax = b — الطريقة التي تستخدمها صيغ closed-form للـ regression
    b = np.array([11.0, 13.0])
    x = np.linalg.solve(A, b)
    print("solve Ax=b -> x =", x.round(4))
    print("check A@x =", (A @ x).round(4))

    # !! الأفضل عددياً: solve بدل inv @ b
    print("determinant =", np.linalg.det(A).round(4))


def eigen() -> None:
    section("4. EIGENVALUES | القيم الذاتية")

    rng = np.random.default_rng(7)
    M = rng.normal(size=(3, 3))
    M = (M + M.T) / 2               # متماثلة (symmetric) => قيم ذاتية حقيقية

    eigvals, eigvecs = np.linalg.eigh(M)
    print("symmetric matrix M =\n", M.round(3))
    print("eigenvalues  =", eigvals.round(3))
    print("eigenvectors =\n", eigvecs.round(3))
    # المعنى: M @ v = λ v — المتجهات التي لا تغيّر اتجاهها الضرب بـ M

    # تطبيق: PCA في sklearn يقوم بتحليل ذاتي لـ covariance
    data = rng.normal(size=(100, 3))
    cov = np.cov(data.T)            # مصفوفة التغاير (3, 3)
    vals = np.linalg.eigvalsh(cov)
    print("cov eigenvalues (PCA directions):", vals.round(3))


def llm_connection() -> None:
    section("5. THE LLM CONNECTION | رياضيات الـ LLM")

    rng = np.random.default_rng(11)
    d_model, d_k = 4, 2             # مصغّر بدل 768 أو 4096
    x = rng.normal(size=(3, d_model))     # (seq_len, d_model)

    W_q = rng.normal(size=(d_model, d_k))  # أوزان الاستعلام
    W_k = rng.normal(size=(d_model, d_k))  # أوزان المفتاح
    q = x @ W_q                           # ← نفس ضرب القسم الأول
    k = x @ W_k

    # attention scores = q @ kᵀ / sqrt(d_k)
    scores = q @ k.T / np.sqrt(d_k)
    print("attention scores =\n", scores.round(3))

    softmax = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    print("row-softmax (attention weights) =\n", softmax.round(3))
    print("← هذا نواة attention في كل Transformer!")


def main() -> None:
    print("NUMPY 03 — LINEAR ALGEBRA: the math of LLMs")
    matrix_multiply()
    norms_and_distances()
    inverse_and_solve()
    eigen()
    llm_connection()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) ولّد W من شكل (768, 768) وbias من (768,) ثم نفّذ
#    forward pass لدفعة (32, 768) وتحقق أن الشكل النهائي (32, 768).
#
# 2) احسب cosine similarity بين 6 embeddings عشوائية (طوّلها لـ 128)
#    وطبع مصفوفة التشابه 6×6 كاملة (مصفوفة Gram).
#
# 3) حل النظام Ax = b يدوياً بـ inv ثم بـ solve وقارن
#    الفرق في النتيجة مع A من شكل (10, 10) عشوائي.
#
# 4) ولّد متجهات v وu عشوائية في 128 بُعداً واحسب
#    Z = Wv - Wu حيث W عشوائية (300, 128) — هل Z ≈ W(v-u)؟
#    (خطية الضرب = خاصية تُستخدم في تحليل أوزان النماذج)
#
# 5) اكتب softmax_stable(s) تطرح max(s) من كل صف قبل الأس
#    (لماذا؟ ما الذي يحدث لـ exp(1000)؟) واختبرها على قيم كبيرة.
# ============================================================

if __name__ == "__main__":
    main()
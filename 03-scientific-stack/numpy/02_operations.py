# ============================================================
# NUMPY 02 — OPERATIONS
# ============================================================
# المتجهية (vectorization): استبدال حلقات for بعمليات مصفوفة.
# Broadcasting: كيف تُجمع مصفوفة 1D مع 2D بأبعاد مختلفة.
# الدوال العامة (ufuncs) والجمع على axis، ووحدة العشوائية.
# هذه العمليات نفسها تُنفَّذ داخل طبقات الشبكات العصبية.
# ============================================================
import numpy as np


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def vectorization() -> None:
    section("1. VECTORIZATION | المتجهية")

    # الطريقة البطيئة: حلقة for (مقارنة تعليمية)
    xs = np.arange(1, 8)
    slow = []
    for x in xs:
        slow.append(x * 2 + 1)

    # الطريقة الصحيحة: عملية واحدة على كل المصفوفة
    fast = xs * 2 + 1
    print("xs    =", xs)
    print("slow  =", slow)
    print("fast  =", fast)

    # عمليات بين مصفوفتين من نفس الحجم (element-wise)
    a = np.array([1, 2, 3, 4])
    b = np.array([10, 20, 30, 40])
    print("a + b =", a + b)
    print("a * b =", a * b)     # ضرب عنصر-بعنصر (وليس مصفوفية!)
    print("a ** 2 =", a ** 2)

    # دوال رياضية تُطبَّق على كل العناصر دفعة واحدة
    print("np.sqrt(a)  =", np.sqrt(a))
    print("np.exp(a)   =", np.exp(a).round(2))
    print("np.log(b)   =", np.log(b).round(2))


def broadcasting() -> None:
    section("2. BROADCASTING | البث")

    # مصفوفة 2D + متجه 1D: الـ 1D "يُبَثّ" على كل الصفوف
    m = np.array([[1, 2, 3],
                  [4, 5, 6]])          # shape (2, 3)
    row = np.array([10, 20, 30])       # shape (3,)  -> يُطابق الأعمدة
    print("m + row =\n", m + row)      # نفس القيمة تُضاف لكل صف

    # هذا بالضبط ما تفعله طبقة Linear: W@x + bias (إزاحة لكل عمود)
    X = np.random.default_rng(0).normal(size=(4, 3))   # (batch=4, features=3)
    bias = np.array([0.5, 1.0, 2.0])                   # (3,)
    out = X + bias                                     # broadcasting
    print("X + bias shape:", out.shape)

    # broadcasting مع العمود: (2,3) + (2,1) => (2,3)
    col = np.array([[100], [200]])     # shape (2, 1)
    print("m + col =\n", m + col)      # يُضاف على كل الأعمدة


def ufuncs_and_axis() -> None:
    section("3. UFUNCS & AXIS | الدوال العامة والمحاور")

    m = np.array([[1.0, 5.0, 3.0],
                  [7.0, 2.0, 9.0]])
    print("m.sum()        =", m.sum(), "(كل شيء معاً)")
    print("m.sum(axis=0)  =", m.sum(axis=0), "(جمع على مستوى الأعمدة)")
    print("m.sum(axis=1)  =", m.sum(axis=1), "(جمع على مستوى الصفوف)")
    # قاعدة الحفظ: axis = المحور الذي "يختفي" بعد الجمع عليه

    print("mean           =", m.mean().round(2))
    print("std            =", m.std().round(2))
    print("min / max      =", m.min(), "/", m.max())
    print("argmin / argmax=", m.argmin(), "/", m.argmax(), "(فهارس مسطّحة)")

    # إحصاءات على محور معيّن: أعلى قيمة في كل عمود
    print("max per column =", m.max(axis=0))

    # normalization: خطوة جاهزة في أي pipeline
    z = (m - m.mean()) / m.std()       # zero mean, unit variance
    print("normalized mean/std:", z.mean().round(6), z.std().round(6))


def random_module() -> None:
    section("4. RANDOM MODULE | العشوائية")

    rng = np.random.default_rng(42)     # Generator حديث + بذور ثابتة

    print("uniform(0,1,5):", rng.random(5).round(3))
    print("integers 1..10 (8):", rng.integers(1, 11, 8))
    print("normal(mu=0,sd=1,5):", rng.normal(0, 1, 5).round(3))

    # توزيع طبيعي كامل — مثل توزيع أوزان في شبكة جديدة
    weights = rng.normal(loc=0.0, scale=0.02, size=(3, 3))
    print("weights (3x3):\n", weights.round(4))

    # اختيار صفوف عشوائية (shuffle/batch sampling)
    idx = rng.permutation(6)
    print("permutation:", idx)

    # اختيار صفوف من مصفوفة (batch من dataset)
    batch = rng.choice(100, size=5, replace=False)
    print("random batch:", batch)


def main() -> None:
    print("NUMPY 02 — OPERATIONS")
    vectorization()
    broadcasting()
    ufuncs_and_axis()
    random_module()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) حوّل هذه الحلقة إلى عملية متجهية واحدة:
#      result = [x**2 / 3 for x in range(20)]
#    وقارن الزمن بـ %timeit (أو time.perf_counter).
#
# 2) ولّد مصفوفة (100, 3) عشوائية واطبع:
#    mean وstd لكل عمود (axis=0)، ثم صفّرها (normalize)
#    ليصبح لكل عمود mean≈0 وstd≈1.
#
# 3) اشرح بثلاث أسطر لماذا: m.shape=(4,3) مع vector.shape=(4,)
#    يفشل في الجمع، لكن (4,3) مع (3,) ينجح.
#
# 4) ولّد 1000 عينة normal وq=50% منها سالبة؛ استخدم mask
#    لطباعة متوسط القيم الموجبة فقط.
#
# 5) بنفس البذرة rng(7) ولّد (2,2) مرتين في متغيرين متتاليين —
#    لماذا اختلفت القيم؟ ثم أعد البذرة وتحقق أنها تتطابق.
# ============================================================

if __name__ == "__main__":
    main()
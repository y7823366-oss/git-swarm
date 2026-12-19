# ============================================================
# NUMPY 01 — BASICS
# ============================================================
# إنشاء المصفوفات وأنواعها (dtype) والأشكال (shape).
# الفهرسة والشرائح على 1D و2D معاً، وفهارس سالبة.
# الشرائط المنطقية (boolean masks) لتصفية المصفوفات —
# نفس الفكرة التي تبني بها attention masks لاحقاً في الـ LLMs.
# ============================================================
import numpy as np


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def creating_arrays() -> None:
    section("1. CREATING ARRAYS | إنشاء المصفوفات")

    a = np.array([1, 2, 3, 4, 5])            # من list عادي
    b = np.array([[1, 2, 3], [4, 5, 6]])     # 2D: مصفوفة 2×3
    print("a =", a, "| ndim:", a.ndim, "| shape:", a.shape)
    print("b =\n", b, "| shape:", b.shape)   # shape = (rows, cols)

    # مصفوفات جاهزة (useful قبل training لتخصيص memory)
    zeros = np.zeros((2, 3))                 # كل القيم أصفار
    ones = np.ones((2, 3))
    full = np.full((2, 3), 7.0)
    arange = np.arange(0, 10, 2)             # مثل range لكن numpy
    linspace = np.linspace(0, 1, 5)          # 5 نقاط بين 0 و1
    print("zeros:\n", zeros)
    print("arange:", arange, "| linspace:", linspace)

    # مصفوفة عشوائية — نفس الفكرة في توليد weights في الشبكات
    rand = np.random.default_rng(42).random((2, 3))
    print("random:\n", rand.round(3))


def dtypes() -> None:
    section("2. DTYPES | نوع البيانات")

    i = np.array([1, 2, 3])                  # int64
    f = np.array([1.0, 2.5, 3.0])            # float64
    mixed = np.array([1, 2.0, "three"])      # كله صار str!
    print("int dtype:  ", i.dtype)
    print("float dtype:", f.dtype)
    print("mixed dtype:", mixed.dtype, "->", mixed)

    # تحويل صريح: التحويل بين الأنواع مهم لتوفير الذاكرة
    print("f.astype(int) ->", f.astype(int))
    print("i.astype(float) ->", i.astype(float))

    big = np.array([1, 2, 3], dtype=np.int8)  # 1 بايت لكل عنصر
    print("int8 itemsize:", big.itemsize, "bytes (vs 8 for int64)")


def indexing_slicing() -> None:
    section("3. INDEXING & SLICING | الفهرسة والشرائح")

    v = np.array([10, 20, 30, 40, 50])
    print("v[0] =", v[0], "| v[-1] =", v[-1])   # الفهرس السالب
    print("v[1:4] =", v[1:4])                    # مثل list slices
    print("v[::2] =", v[::2])                    # خطوة كل عنصرين
    print("v[::-1] =", v[::-1])                  # عكس المصفوفة

    m = np.arange(12).reshape(3, 4)  # 2D: صفوف وأعمدة
    print("m =\n", m)
    print("m[1, 2] =", m[1, 2])       # صف 1، عمود 2
    print("m[0, :] =", m[0, :])       # الصف الأول كاملاً
    print("m[:, -1] =", m[:, -1])     # آخر عمود في كل صف
    print("m[1:, 2:] =\n", m[1:, 2:]) # ربع المصفوفة

    # !! مهم: الشرائح view وليس نسخة — التعديل يرجع للأصل
    sub = v[1:3]
    sub[0] = 999
    print("after sub[0]=999 -> v =", v)


def boolean_masks() -> None:
    section("4. BOOLEAN MASKS | الشرائط المنطقية")

    scores = np.array([72, 35, 91, 58, 44, 88, 67, 30])
    print("scores =", scores)

    mask = scores > 50                      # مصفوفة True/False
    print("scores > 50 ->", mask)
    print("filtered:", scores[mask])        # نستخدمها كتصفية
    print("count passing:", mask.sum())     # True = 1 في الجمع

    # شرط مركّب (and/or بـ & و | مع الأقواس!)
    both = (scores > 40) & (scores < 90)
    print("40 < x < 90:", scores[both])

    # np.where: شرط ثلاثي على مستوى المصفوفة
    grades = np.where(scores >= 50, "pass", "fail")
    print("grades:", grades)
    print("scores with fail -> 0:", np.where(scores < 50, 0, scores))

    # 2D mask: كل صف فيه قيمة أكبر من 5
    m = np.array([[1, 9], [3, 4], [6, 2], [8, 8]])
    rows = (m > 5).any(axis=1)              # axis=1 => على مستوى الصفوف
    print("rows with any value > 5:", rows)
    print(m[rows])


def main() -> None:
    print("NUMPY 01 — BASICS")
    creating_arrays()
    dtypes()
    indexing_slicing()
    boolean_masks()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) أنشئ مصفوفة 4×4 من linspace بين 0 و27، واطبع:
#    آخر صف، العمود الثاني، والزاوية السفلية اليسرى (m[-1, 0]).
#
# 2) ولّد 1000 قيمة عشوائية (np.random.default_rng) وطبع:
#    عدد القيم بين 0.25 و0.75 باستخدام mask واحد فقط.
#
# 3) حوّل مصفوفة float64 إلى float16 وقارن .nbytes
#    قبل وبعد التحويل (memory footprint).
#
# 4) اكتب دالة passing_rate(scores) ترجع نسبة من نجح (>=50)
#    بدون حلقة for — فقط mask.sum() / len(scores).
#
# 5) جرّب: sub = m[0]; sub[0] = -1 ثم تحقق أن m تغيّرت (view)،
#    وبعدها sub = m[0].copy() وكرر التجربة (نسخة مستقلة).
# ============================================================

if __name__ == "__main__":
    main()
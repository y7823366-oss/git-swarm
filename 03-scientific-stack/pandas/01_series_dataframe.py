# ============================================================
# PANDAS 01 — SERIES & DATAFRAME
# ============================================================
# الـ Series عمود واحد بفهرس، والـ DataFrame جدول أعمدة.
# الإنشاء من قواميس وقوائم، والفهرسة، وloc/iloc للوصول.
# عمليات الأعمدة: كل عمود يُعامَل كمصفوفة numpy.
# ============================================================
import numpy as np
import pandas as pd


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def series_basics() -> None:
    section("1. SERIES | السلاسل")

    s = pd.Series([10, 20, 30, 40], name="tokens")
    print(s)
    print("name:", s.name, "| dtype:", s.dtype, "| values:", s.values)

    # Series بفهرس مخصص (labels بدل 0..n)
    s2 = pd.Series([1.5, 2.5], index=["loss", "accuracy"], name="metrics")
    print(s2)
    print("s2['loss'] =", s2["loss"])

    # عمليات حسابية على كامل السلسلة (مثل numpy)
    print("s * 2 ->\n", s * 2)
    print("s.mean() =", s.mean(), "| s.describe():\n", s.describe().round(2))


def dataframe_creation() -> None:
    section("2. DATAFRAME | جداول البيانات")

    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        # من قاموس: كل مفتاح = عمود
        "epoch": [1, 2, 3, 4, 5],
        "loss": [2.3, 1.7, 1.1, 0.8, 0.5],
        "accuracy": [0.41, 0.58, 0.72, 0.83, 0.90],
    })
    df["lr"] = 0.1 * (0.8 ** df.index)   # عمود جديد بحساب على عمود آخر
    print(df)

    # من قائمة قواميس (صف لكل قاموس) — نمط بيانات سجلات
    records = pd.DataFrame([
        {"model": "tiny", "params_m": 10, "tokens_b": 0.5},
        {"model": "small", "params_m": 40, "tokens_b": 2.0},
        {"model": "base", "params_m": 110, "tokens_b": 8.0},
    ])
    print(records)

    # فهارس: الرقم الافتراضي أو مخصص
    df.index = ["e1", "e2", "e3", "e4", "e5"]
    print("with custom index:\n", df)


def loc_iloc() -> None:
    section("3. loc / iloc | الوصول للانتقاء")

    df = pd.DataFrame(
        {"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]},
        index=["r0", "r1", "r2", "r3"],
    )

    # iloc: بالـ positions (مثل numpy — أرقام فقط)
    print("df.iloc[0]    -> row 0:\n", df.iloc[0])
    print("df.iloc[1:3]  ->\n", df.iloc[1:3])
    print("df.iloc[0, 1] ->", df.iloc[0, 1])

    # loc: بالـ labels (أسماء الفهرس/الأعمدة)
    print("df.loc['r2']  ->\n", df.loc["r2"])
    print("df.loc['r1':'r3', 'a'] ->\n", df.loc["r1":"r3", "a"])

    # عمود كامل بطريقتين
    print("df['b'] =", df["b"].tolist(), "| df.b =", df.b.tolist())


def column_operations() -> None:
    section("4. COLUMN OPERATIONS | عمليات الأعمدة")

    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "tokens": rng.integers(50, 500, 6),
        "loss": rng.uniform(0.5, 3.0, 6).round(2),
    }, index=[f"run{i}" for i in range(6)])

    # عمود جديد = عملية على أعمدة موجودة (vectorized)
    df["pct"] = (df["tokens"] / df["tokens"].max() * 100).round(1)
    print(df)

    # دوال جاهزة على الأعمدة
    print("\nloss stats:\n", df["loss"].describe().round(3))
    print("max loss row:", df["loss"].idxmax())

    # apply: دالة Python على كل عنصر (أبطأ لكن مرن)
    df["loss_cat"] = df["loss"].apply(lambda v: "good" if v < 1.5 else "bad")
    print("\nwith apply:\n", df)

    # أعمدة: إضافة/حذف
    df2 = df.drop(columns=["pct"])
    print("columns after drop:", df2.columns.tolist())


def main() -> None:
    print("PANDAS 01 — SERIES & DATAFRAME")
    series_basics()
    dataframe_creation()
    loc_iloc()
    column_operations()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) أنشئ Series من درجات 5 مواد بفهرس أسماء المواد،
#    ثم أضف عموداً... تقصد: احسب المعدل والمادة الأولى المرتبة
#    باستخدام idxmax().
#
# 2) ابنِ DataFrame بـ 3 أعمدة من قواميس، ثم استخدم loc
#    لاستخراج الصفوف من 2 حتى 4 لعمودين معيّنين فقط.
#
# 3) ولّد عمود tokens عشوائي (1000 قيمة) وعمود loss له علاقة
#    عكسية تقريبية: loss = 3000/tokens + ضوضاء. اطبع correlation
#    باستخدام df.corr().
#
# 4) أضف عموداً rank=ranks لعمود loss (الأصغر=1) باستخدام
#    df["loss"].rank(). ثم رتّب الجدول به.
#
# 5) حوّل عمود loss من float إلى int ثم رجّعه بـ astype
#    وراقب نوع البيانات في .dtypes قبل وبعد.
# ============================================================

if __name__ == "__main__":
    main()
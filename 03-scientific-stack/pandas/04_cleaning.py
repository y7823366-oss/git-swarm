# ============================================================
# PANDAS 04 — DATA CLEANING
# ============================================================
# أنماط التنظيف الحقيقية: قيم مفقودة (isna/fillna/dropna)،
# صفوف مكررة (drop_duplicates)، وتحويل الأنواع (astype).
# الدمج بـ merge (مثل SQL JOIN) والتجميع بـ concat.
# ============================================================
import numpy as np
import pandas as pd


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def make_messy() -> pd.DataFrame:
    """جدول مقيس من تجارب تدريب مع عيوب مقصودة."""
    rng = np.random.default_rng(1)
    n = 40
    df = pd.DataFrame({
        "model": rng.choice(["tiny", "small", "base"], n),
        "loss": rng.uniform(0.4, 3.0, n).round(2),
        "tokens_b": rng.integers(1, 50, n),
        "status": rng.choice(["done", "running", "done"], n),
    })
    # حقن عيوب: مفقود، مكررات، أرقام كنصوص، مسافات
    df.loc[[3, 7, 15, 22, 30], "loss"] = np.nan          # مفقود
    df = pd.concat([df, df.iloc[[0, 5, 5]]], ignore_index=True)  # مكرر
    df["tokens_b"] = df["tokens_b"].astype(object)         # نسمح بنص مخلوط
    df.loc[9, "tokens_b"] = "unknown"                     # خطأ نوع
    df.loc[11, "model"] = " base "                        # مسافات
    return df


def missing_data() -> None:
    section("1. MISSING DATA | القيم المفقودة")

    df = make_messy()
    print("NaN counts per column:\n", df.isna().sum())
    print("rows with ANY NaN:", df.isna().any(axis=1).sum())

    # استراتيجية 1: الحذف (لو المفقود قليل ونسبي)
    print("\nafter dropna:", len(df.dropna()), "rows left")

    # استراتيجية 2: التعبئة بالوسيط داخل عمود (أشيع عملياً)
    df["loss_filled"] = df["loss"].fillna(df["loss"].median())
    print("filled median:", df["loss_filled"].round(2).head())

    # استراتيجية 3: التعبئة بالأمام (للسلاسل الزمنية)
    s = pd.Series([1.0, np.nan, 1.4, np.nan, 2.0])
    print("ffill:\n", s.ffill().tolist())

    # استراتيجية 4: تعبئة بمتوسط مجموعة (تمهيد لدرس groupby)
    df["loss_grp"] = df.groupby("model")["loss"].transform(
        lambda s: s.fillna(s.median()))
    print("group-filled head:\n", df[["model", "loss", "loss_grp"]].head(6).round(2))


def duplicates_and_types() -> None:
    section("2. DUPLICATES & TYPES | المكررات والأنواع")

    df = make_messy()
    print("duplicated rows:", df.duplicated().sum())
    df = df.drop_duplicates()
    print("after drop_duplicates:", len(df), "rows")

    # توحيد النص: strip ثم lower (عيوب شائعة جداً)
    df["model"] = df["model"].str.strip().str.lower()
    print("unique models:", df["model"].unique().tolist())

    # أنواع خاطئة: tokens_b فيها نص -> تنظيف ثم رقمي
    print("tokens_b dtype:", df["tokens_b"].dtype)
    df["tokens_b"] = pd.to_numeric(df["tokens_b"], errors="coerce")
    bad = df["tokens_b"].isna()
    df.loc[bad, "tokens_b"] = df["tokens_b"].median()
    print("tokens_b after to_numeric:", df["tokens_b"].dtype)

    # تحويل صريح للأنواع
    df["loss"] = df["loss"].astype(float)
    print("\ndtypes now:\n", df.dtypes)


def merging_concat() -> None:
    section("3. MERGE & CONCAT | الدمج والتجميع")

    # جدولان: النتائج + بيانات وصفية عن النماذج
    results = make_messy().drop(columns=["status"]).head(6)
    meta = pd.DataFrame({
        "model": ["tiny", "small", "base"],
        "params_m": [10, 40, 110],
        "layers": [6, 12, 24],
    })

    # inner join: الصفوف المتطابقة المفاتيح فقط
    print("inner:\n", results.merge(meta, on="model"))

    # left join: كل صفوف الأيسر + ما يطابق (NA للباقي)
    left = pd.DataFrame({"model": ["tiny", "base", "huge"],
                         "runs": [3, 5, 1]})
    print("\nleft:\n", left.merge(meta, on="model", how="left"))

    # concat: لصق أفقي أو عمودي (بدون مفاتيح)
    a = pd.DataFrame({"x": [1, 2]})
    b = pd.DataFrame({"x": [3, 4]})
    print("\nconcat vertical:\n", pd.concat([a, b], ignore_index=True))

    # concat أفقي مع أعمدة مختلفة
    print("concat horizontal:\n", pd.concat([a, b.T], axis=1))


def full_cleanup_pipeline() -> None:
    section("4. FULL PIPELINE | خط التنظيف الكامل")

    df = make_messy()
    # نفس الخطوات الأربع بترتيب احترافي
    df = df.drop_duplicates()                          # 1) مكررات
    df["model"] = df["model"].str.strip().str.lower()  # 2) نصوص
    df["tokens_b"] = pd.to_numeric(df["tokens_b"], errors="coerce")
    df["tokens_b"] = df["tokens_b"].fillna(df["tokens_b"].median())
    df["loss"] = df.groupby("model")["loss"].transform(
        lambda s: s.fillna(s.median()))                 # 3) مفقود ذكي
    df = df.reset_index(drop=True)
    print(df.head(8))
    print("\nremaining NaNs:", int(df.isna().sum().sum()))


def main() -> None:
    print("PANDAS 04 — DATA CLEANING")
    missing_data()
    duplicates_and_types()
    merging_concat()
    full_cleanup_pipeline()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) ولّد عمود تاريخ (100 يوم) فيه 15% NaN وأصلحه بثلاث
#    استراتيجيات مختلفة وقارن النتائج برسم خطي (درس matplotlib قادم).
#
# 2) ما الفرق بين drop_duplicates() وdrop_duplicates(subset=["model"])؟
#    جرّبه على make_messy واحتفظ بأول ظهور فقط (keep="first").
#
# 3) ادمج جدول results مع meta بـ how="outer" وشاهد صفوف huge
#    وصفوف لم تظهر في الأيسر.
#
# 4) استخدم pd.to_datetime لتحويل عمود نصي لتواريخ ثم استخرج
#    الشهر بـ .dt.month.
#
# 5) اكتب دالة quick_report(df) تطبع: الشكل، عدد المكررات،
#    عدد المفقودات لكل عمود، والأنواع — صارت روتينك الأول
#    مع أي CSV جديد.
# ============================================================

if __name__ == "__main__":
    main()
# ============================================================
# PANDAS 02 — FILTERING & SORTING
# ============================================================
# فلترة الجداول بشرط منطقي (boolean mask على DataFrame)،
# وquery للكتابة بصيغة نصية، والترتيب بـ sort_values.
# value_counts لتكرار القيم، وapply/map للتحويل على الأعمدة.
# ============================================================
import numpy as np
import pandas as pd


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def make_data() -> pd.DataFrame:
    """بيانات اصطناعية: تجارب تدريب نماذج صغيرة."""
    rng = np.random.default_rng(42)
    n = 30
    return pd.DataFrame({
        "model": rng.choice(["tiny", "small", "base"], n),
        "tokens_b": rng.integers(1, 50, n),            # مليار توكن
        "loss": rng.uniform(0.4, 3.5, n).round(2),
        "hours": rng.integers(1, 24, n),
        "converged": rng.random(n) > 0.5,
    })


def boolean_filtering() -> None:
    section("1. BOOLEAN FILTERING | الفلترة المنطقية")

    df = make_data()
    print(df.head())

    # شرط واحد: يعيد Series من True/False ثم نستخدمه كتصفية
    good = df["loss"] < 1.0
    print("\nloss < 1.0 ->\n", df[good])

    # شرط مركّب: & و | و ~ مع الأقواس (إلزامية!)
    both = df[(df["loss"] < 1.0) & (df["model"] == "base")]
    print("\nbase & loss<1.0 ->\n", both)

    # isin: البديل الأنظف لـ (a==x | a==y | a==z)
    subset = df[df["model"].isin(["tiny", "small"])]
    print("\nmodel in (tiny, small):", len(subset), "rows")

    # notna / بين قيمتين
    mid = df[df["hours"].between(5, 15)]
    print("hours 5..15:", len(mid), "rows")


def query_method() -> None:
    section("2. QUERY | الاستعلام النصي")

    df = make_data()
    # نفس الفلترة لكن بصيغة SQL-like (أسماء الأعمدة مباشرة)
    print(df.query("loss < 1.0 and model == 'tiny'").head())
    print("\nwith variables:")
    threshold = 0.8
    print(df.query("loss < @threshold").head())  # @ = متغير خارجي
    print("\nquery('tokens_b > 20', rows)... count:",
          len(df.query("tokens_b > 20")))


def sorting() -> None:
    section("3. SORTING | الترتيب")

    df = make_data()
    print("sort by loss (asc):\n", df.sort_values("loss").head())
    print("\nsort by tokens_b desc:\n",
          df.sort_values("tokens_b", ascending=False).head(3))

    # ترتيب متعدد المفاتيح: الأولوية لـ model ثم loss
    print("\nmulti-key sort:\n",
          df.sort_values(["model", "loss"]).head())

    # فهرس مرتب حسب القيمة
    print("\nsorted_index head:", df.loss.sort_values().index[:5].tolist())


def value_counts() -> None:
    section("4. VALUE_COUNTS | تكرار القيم")

    df = make_data()
    counts = df["model"].value_counts()
    print(counts)
    print("as fractions:\n", df["model"].value_counts(normalize=True).round(2))

    # تكرار في أعمدة رقمية مع bins
    binned = pd.cut(df["loss"], bins=[0, 1, 2, 3, 4],
                    labels=["<1", "1-2", "2-3", "3+"])
    print("\nbinned loss:\n", binned.value_counts())


def apply_and_map() -> None:
    section("5. APPLY / MAP | التحويل على القيم")

    df = make_data().head(8)

    # map: جدول تحويل مباشر (أبطأ شوية لكن للقيم المتكررة)
    labels = {"tiny": 0, "small": 1, "base": 2}
    df["model_code"] = df["model"].map(labels)
    print(df[["model", "model_code"]])

    # apply: دالة بحرية على كل صف/عمود
    df["tier"] = df["loss"].apply(
        lambda v: "🟢" if v < 1.0 else ("🟡" if v < 2.0 else "🔴"))
    print("\nwith tier:\n", df)

    # apply على المحور 1: دالة تستقبل صفاً كاملاً
    df["efficiency"] = df.apply(
        lambda row: round(row["tokens_b"] / row["hours"], 1), axis=1)
    print("\nwith efficiency:\n", df)


def main() -> None:
    print("PANDAS 02 — FILTERING & SORTING")
    boolean_filtering()
    query_method()
    sorting()
    value_counts()
    apply_and_map()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) استخرج الصفوف التي فيها converged == True وloss < 1.5
#    مرتبة تنازلياً حسب tokens_b (طريقتين: mask و query).
#
# 2) أضف عمود efficiency = tokens_b / hours بـ apply على axis=1
#    ثم بعمود مباشرة، وتأكد أن النتائج متطابقة.
#
# 3) ولّد عمود model بـ 1000 قيمة عشوائية من 4 فئات،
#    وطبع نسبة كل فئة بـ normalize=True.
#
# 4) استخدم pd.cut لتقسيم hours إلى 3 فئات (ساعات قليلة/متوسطة/كثيرة)
#    واحسب متوسط loss داخل كل فئة (value_counts على الأسماء ثم groupby
#    — تمهيد لدرس الدرس القادم!).
#
# 5) ما الفرق بين map وapply؟ اكتب مثالاً يفشل فيه map
#    (دالة lambda معطاة لـ map) ويحتاج apply.
# ============================================================

if __name__ == "__main__":
    main()
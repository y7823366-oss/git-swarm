# ============================================================
# PANDAS 03 — GROUPBY & AGGREGATION
# ============================================================
# تقسيم الجدول إلى مجموعات ثم تجميع: split-apply-combine.
# agg للدوال المتعددة، transform للإبقاء على الطول،
# وpivot_table لجداول محورية مثل تقارير Excel.
# ============================================================
import numpy as np
import pandas as pd


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def make_data() -> pd.DataFrame:
    """سجل تجارب تدريب: نموذج × مجموعة بيانات × نتيجة."""
    rng = np.random.default_rng(7)
    n = 60
    models = rng.choice(["tiny", "small", "base"], n)
    datasets = rng.choice(["wiki", "news", "code"], n)
    return pd.DataFrame({
        "model": models,
        "dataset": datasets,
        "loss": (rng.uniform(0.5, 3.0, n)
                 + pd.Series(models).map({"tiny": 0.6, "small": 0.3, "base": -0.1}).to_numpy()).round(2),
        "hours": rng.integers(1, 30, n),
        "score": rng.uniform(30, 99, n).round(1),
    })


def basic_groupby() -> None:
    section("1. BASIC GROUPBY | التقسيم ثم الجمع")

    df = make_data()
    print(df.head())

    # split -> apply -> combine
    print("\nmean loss per model:\n", df.groupby("model")["loss"].mean().round(2))

    # عدة أعمدة数值 دفعة واحدة
    print("\nseveral columns at once:\n",
          df.groupby("model")[["loss", "hours", "score"]].mean().round(2))

    # groupby عمودين: crosses (تقاطع النموذج × البيانات)
    print("\nmodel x dataset mean score:\n",
          df.groupby(["model", "dataset"])["score"].mean().round(1).unstack())


def agg() -> None:
    section("2. AGG | تجميعات متعددة")

    df = make_data()

    # دالة واحدة لعمود
    print(df.groupby("model")["loss"].agg(["mean", "min", "max"]).round(2))

    # دوال مختلفة لكل عمود — الأهم عملياً
    summary = df.groupby("dataset").agg(
        mean_loss=("loss", "mean"),
        total_hours=("hours", "sum"),
        best_score=("score", "max"),
        n_runs=("loss", "count"),
    ).round(2)
    print("\nnamed aggregation:\n", summary)

    # دالة مخصصة (lambda) داخل agg
    print("\nwith lambda:\n",
          df.groupby("model").agg(rng_loss=("loss", lambda s: round(s.std(), 2))))


def transform() -> None:
    section("3. TRANSFORM | إبقاء شكل الجدول")

    df = make_data()

    # transform: عملية على كل مجموعة ثم تُعاد لصفوفها الأصلية
    df["loss_z"] = df.groupby("model")["loss"].transform(
        lambda s: (s - s.mean()) / s.std())
    print(df[["model", "loss", "loss_z"]].round(3).head(8))

    # الفكرة: mean لكل مجموعة تُبَثّ على صفوفها (بث على مستوى المجموعات)
    df["model_avg"] = df.groupby("model")["loss"].transform("mean")
    df["beats_avg"] = df["loss"] < df["model_avg"]
    print("\nrows beating their model average:", df["beats_avg"].sum(), "/", len(df))


def pivot_table() -> None:
    section("4. PIVOT_TABLE | الجداول المحورية")

    df = make_data()

    # جدول محوري: صفوف × أعمدة × قيمة مجمّعة
    pt = df.pivot_table(
        values="loss",
        index="model",
        columns="dataset",
        aggfunc="mean",
    ).round(2)
    print(pt)

    # مع هامش إجمالي (margins) مثل تقارير Excel
    pt2 = df.pivot_table(
        values=["loss", "score"],
        index="model",
        columns="dataset",
        aggfunc="mean",
        margins=True,
        margins_name="ALL",
    ).round(2)
    print("\nwith margins:\n", pt2)


def main() -> None:
    print("PANDAS 03 — GROUPBY & AGGREGATION")
    basic_groupby()
    agg()
    transform()
    pivot_table()
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) استخدم نفس make_data: احسب عدد التجارب ونسبة المنجزة
#    (score > 60) لكل model بـ agg واحد فيه named aggregation.
#
# 2) باعتماد transform أضف عمود pct_of_best: نسبة loss من
#    أفضل (أقل) loss داخل مجموعته — أي من الأقرب للقياسي.
#
# 3) ابنِ pivot_table فيها score كقيم و model كصفوف و
#    dataset كأعمدة، ثم استخدم .stack() لتحويلها لـ MultiIndex Series.
#
# 4) ما الفرق بين agg("mean") وtransform("mean")؟ اكتب سطرين
#    يثبتان الفرق في الشكل (shape) للنتيجة.
#
# 5) ولّد بيانات موظفين (اسم، قسم، راتب) بـ 200 صف،
#    وأوجد أعلى راتب في كل قسم باستخدام groupby + idxmax.
# ============================================================

if __name__ == "__main__":
    main()
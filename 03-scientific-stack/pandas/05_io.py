# ============================================================
# PANDAS 05 — I/O: CSV & JSON
# ============================================================
# قراءة وكتابة الملفات: to_csv/read_csv وread_json/to_json.
# (Excel: pd.read_excel يحتاج openpyxl — نفس الواجهة تقريباً.)
# المشروع: توليد CSV مبيعات إلكترونية فوضوي ثم تنظيفه وتحليله.
# ============================================================
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def generate_messy_ecommerce_csv(path: Path) -> Path:
    """توليد CSV مبيعات فيه عيوب مقصودة — كما يحدث في الواقع."""
    rng = np.random.default_rng(99)
    n = 300
    products = ["laptop", "phone", "tablet", "monitor", "keyboard"]
    regions = ["NA", "EU", "APAC", "MEA"]

    df = pd.DataFrame({
        "order_id": [f"ORD-{i:04d}" for i in range(n)],
        "product": rng.choice(products, n),
        "region": rng.choice(regions, n),
        "quantity": rng.integers(1, 8, n),
        "unit_price": rng.uniform(20, 1500, n).round(2),
        "date": pd.Timestamp("2026-01-01")
                + pd.to_timedelta(rng.integers(0, 330, n), unit="D"),
    })
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    # --- حقن الفوضى ---
    df.loc[rng.choice(n, 18, replace=False), "revenue"] = np.nan   # مبيعات مفقودة
    df.loc[rng.choice(n, 10, replace=False), "region"] = None      # مناطق ناقصة
    df = pd.concat([df, df.iloc[[3, 42, 100]]], ignore_index=True)  # طلبات مكررة
    df.loc[rng.choice(n, 7, replace=False), "quantity"] = -1        # سالب (مرتجع؟)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved messy CSV -> {path}  ({len(df)} rows)")
    return path


def csv_io(path: Path) -> None:
    section("1. CSV READ / WRITE")

    df = pd.read_csv(path)                 # قراءة بسيطة
    print(df.head(3))
    print("shape:", df.shape, "| dtypes:\n", df.dtypes.to_string())

    # خيارات مهمة: أعمدة محددة، أنواع، فهارس
    light = pd.read_csv(path, usecols=["product", "revenue"])
    print("\nlight read shape:", light.shape)

    # كتابة مع فلترة عمود الفهرس
    out = path.parent / "clean_head.csv"
    light.head(5).to_csv(out, index=False)
    print("written ->", out)


def json_io() -> None:
    section("2. JSON READ / WRITE")

    df = pd.DataFrame({
        "model": ["tiny", "small", "base"],
        "metrics": [{"loss": 2.1, "acc": 0.41},
                    {"loss": 1.3, "acc": 0.66},
                    {"loss": 0.8, "acc": 0.85}],
    })
    jpath = DATA_DIR / "models.json"
    df.to_json(jpath, orient="records", indent=2)
    print("saved ->", jpath)

    back = pd.read_json(jpath)
    print(back)
    # explode: تفجير سجل قواميس إلى صفوف (normalizing)
    exploded = back.join(
        pd.json_normalize(back.pop("metrics")))
    print("\nnested metrics flattened:\n", exploded)


def clean_and_analyze(path: Path) -> None:
    section("3. MESSY -> CLEAN PIPELINE")

    df = pd.read_csv(path)
    print("BEFORE: shape", df.shape)
    print("NaNs:\n", df.isna().sum()[lambda s: s > 0])

    # 1) تكرارات الطلبات
    df = df.drop_duplicates(subset=["order_id"])
    # 2) كميات سالبة -> مطلقة (مرتجعات مسجلة بشكل سيئ)
    df["quantity"] = df["quantity"].abs()
    # 3) revenue مفقود: إعادة حسابه من quantity*unit_price
    df["revenue"] = df["revenue"].fillna(
        (df["quantity"] * df["unit_price"]).round(2))
    # 4) مناطق ناقصة -> فئة "UNKNOWN" بدل الحذف
    df["region"] = df["region"].fillna("UNKNOWN")
    # 5) التاريخ لنوع datetime للاستخدام الزمني
    df["date"] = pd.to_datetime(df["date"])

    print("\nAFTER: shape", df.shape, "| NaNs:", int(df.isna().sum().sum()))

    # تحليل سريع بعد التنظيف
    by_product = df.groupby("product")["revenue"].sum().sort_values(
        ascending=False).round(0)
    print("\nRevenue by product:\n", by_product)
    print("\nRevenue by region:\n",
          df.groupby("region")["revenue"].sum().round(0))
    monthly = df.set_index("date").resample("ME")["revenue"].sum()
    print("\nMonthly revenue (tail):\n", monthly.tail(4).round(0))

    # حفظ النسخة النظيفة
    clean = path.parent / "ecommerce_clean.csv"
    df.to_csv(clean, index=False)
    print("\nSaved clean CSV ->", clean)


def main() -> None:
    print("PANDAS 05 — I/O")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = generate_messy_ecommerce_csv(DATA_DIR / "ecommerce_raw.csv")
    csv_io(path)
    json_io()
    clean_and_analyze(path)
    print("\n✔ Done.")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) اقرأ ecommerce_raw.csv مع dtype={"region": "category"}
#    وقارن الذاكرة (.memory_usage(deep=True)) مع القراءة العادية.
#
# 2) ولّد CSV به أعمدة مفقودة نصفها تقريباً، ثم احذف الأعمدة
#    التي فيها أكثر من 50% NaN باستخدام isna().mean().
#
# 3) استخدم read_csv مع parse_dates=["date"] وindex_col="order_id"
#    واستخرج بيانات الشهر الأول فقط بـ .loc["2026-01"].
#
# 4) صدّر نتائج تحليل المنتجات إلى JSON بـ to_json(orient="records")
#    ثم أعد قراءته وتحقق تطابق القيم.
#
# 5) أضف عمود revenue_per_qty ثم احفظ CSV بفاصل منقوطة
#    (sep=";") وافتح فكرياً كيف يختلف read_csv لقراءته.
# ============================================================

if __name__ == "__main__":
    main()
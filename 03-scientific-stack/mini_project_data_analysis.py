# ============================================================
# MINI PROJECT — تحليل بيانات كامل من البداية للنهاية
# ============================================================
# يجمع كل ما تعلمته في هذا الموديول في مشروع واحد:
# توليد dataset → pandas cleaning → aggregations → 4 رسوم PNG
# → نموذج sklearn → تقرير نهائي.
# شغّله بـ:  python mini_project_data_analysis.py
# ============================================================
"""
End-to-end data analysis mini project.

PIPELINE (this is the real workflow, no toy shortcuts):
  1. GENERATE  — synthetic e-commerce sales, deliberately messy.
  2. LOAD      — pd.read_csv.
  3. CLEAN     — types, missing values, duplicates, outliers.
  4. ANALYZE   — groupby, pivot, trends.
  5. PLOT      — 4 charts saved as PNG.
  6. MODEL     — predict monthly revenue with LinearRegression.
  7. REPORT    — print a summary you could paste into a README.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # رسم بلا نافذة — نحفظ PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

OUT_DIR = Path(__file__).parent / "output"


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


# ── 1) GENERATE: dataset فوضوي مقصود ─────────────────────────
def generate_raw_data(path: Path) -> Path:
    """18 شهراً من مبيعات 5 منتجات، مع عيوب واقعية:
    قيم مفقودة، تكرارات، نص بأحجام مختلفة، وoutliers."""
    rng = np.random.default_rng(2024)
    products = {
        "laptop":   (900, 300),
        "phone":    (500, 120),
        "tablet":   (350, 80),
        "monitor":  (250, 60),
        "keyboard": (60, 20),
    }
    regions = ["NA", "EU", "APAC", "MEA"]
    months = pd.date_range("2024-01-01", periods=18, freq="MS")

    rows = []
    for m in months:
        base = 1.0 + 0.06 * (m.month + 12 * m.year) % 18   # نمو شهري
        for _ in range(40):
            p = rng.choice(list(products))
            price, qty = products[p]
            rows.append({
                "date": m + pd.Timedelta(days=int(rng.integers(0, 28))),
                "product": rng.choice([p, p.upper(), f" {p} "]),  # نص متسخ
                "region": rng.choice(regions),
                "unit_price": price * rng.uniform(0.85, 1.15),
                "qty": max(1, int(rng.normal(qty * base, qty * 0.4))),
                "returned": rng.random() < 0.05,
            })
    df = pd.DataFrame(rows)

    # حقن عيوب:
    df.loc[df.sample(30, random_state=1).index, "unit_price"] = np.nan
    df = pd.concat([df, df.sample(15, random_state=2)])       # duplicates
    df.loc[df.sample(5, random_state=3).index, "qty"] *= 25   # outliers

    df.to_csv(path, index=False)
    print(f"raw data → {path.name}  ({len(df)} rows)")
    return path


# ── 2+3) LOAD & CLEAN ─────────────────────────────────────────
def load_and_clean(path: Path) -> pd.DataFrame:
    section("LOAD & CLEAN")
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"loaded: {len(df)} rows, {df.isna().sum().sum()} missing, "
          f"{df.duplicated().sum()} dupes")

    df = df.drop_duplicates()
    df["product"] = df["product"].str.strip().str.lower()
    # تعبئة الأسعار المفقودة بوسيط المنتج نفسه (وليس العام!)
    df["unit_price"] = df.groupby("product")["unit_price"].transform(
        lambda s: s.fillna(s.median())
    )
    # قصّ الـ outliers: كل ما يتجاوز 3× الوسيط للمنتج
    cap = df.groupby("product")["qty"].transform(lambda s: s.median() * 3)
    df["qty"] = df["qty"].clip(upper=cap)
    df["revenue"] = df["unit_price"] * df["qty"]
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()

    print(f"cleaned : {len(df)} rows, {df.isna().sum().sum()} missing")
    return df


# ── 4) ANALYZE ────────────────────────────────────────────────
def analyze(df: pd.DataFrame) -> None:
    section("ANALYZE")
    by_product = df.groupby("product")["revenue"].agg(["sum", "mean", "count"])
    by_product = by_product.sort_values("sum", ascending=False)
    print("\nrevenue by product:")
    print(by_product.round(0).to_string())

    monthly = df[~df["returned"]].groupby("month")["revenue"].sum()
    print(f"\nbest month : {monthly.idxmax():%Y-%m}  ({monthly.max():,.0f})")
    print(f"growth     : {monthly.iloc[-1] / monthly.iloc[0] - 1:+.1%} "
          "across the period")

    pivot = df.pivot_table(index="month", columns="region",
                           values="revenue", aggfunc="sum").round(0)
    print("\nrevenue by month × region (first 3 rows):")
    print(pivot.head(3).to_string())
    return monthly


# ── 5) PLOT: 4 رسوم PNG ───────────────────────────────────────
def plot_all(df: pd.DataFrame) -> None:
    section("PLOTS → PNG")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("git-swarm · Module 03 Mini Project — Sales Analysis")

    monthly = df.groupby("month")["revenue"].sum()

    ax = axes[0, 0]                                        # trend line
    ax.plot(monthly.index, monthly.values / 1000, marker="o")
    ax.set_title("Monthly revenue (k$)")

    ax = axes[0, 1]                                        # bar per product
    top = df.groupby("product")["revenue"].sum().sort_values()
    ax.barh(top.index, top.values / 1000)
    ax.set_title("Total revenue by product (k$)")

    ax = axes[1, 0]                                        # histogram
    ax.hist(df["unit_price"], bins=30, color="teal", alpha=0.8)
    ax.set_title("Distribution of unit prices")

    ax = axes[1, 1]                                        # scatter region
    for region, g in df.groupby("region"):
        ax.scatter(g["qty"], g["unit_price"], s=8, alpha=0.4, label=region)
    ax.legend(fontsize=7)
    ax.set_title("qty vs price by region")
    ax.set_xlabel("qty"); ax.set_ylabel("price")

    fig.tight_layout()
    out = OUT_DIR / "sales_analysis.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved → {out}")

    # رسم إضافي منفصل: revenue + خط الانحدار لاحقاً
    return monthly


# ── 6) MODEL: توقّع إيرادات الشهر القادم ──────────────────────
def model_monthly(monthly: pd.Series) -> None:
    section("MODEL — next month revenue")
    X = np.arange(len(monthly)).reshape(-1, 1)
    y = monthly.values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=4, shuffle=False           # split زمني!
    )
    model = LinearRegression().fit(X_tr, y_tr)
    r2 = r2_score(y_te, model.predict(X_te))

    next_month = model.predict([[len(monthly)]])[0]
    slope = model.coef_[0]
    print(f"trend      : {slope:,.0f}$ per month")
    print(f"R² (last 4): {r2:.3f}")
    print(f"prediction : next month ≈ {next_month:,.0f}$")


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1. غيّر الـ seed وغيّر عدد المنتجات، وأعد تشغيل المشروع كاملاً.
# 2. استبدل وسيط المنتج بـ mean بدل median في التنظيف — أيهما
#    أمتن أمام outliers؟ لماذا؟
# 3. أضف رابعاً في الرسم: pie chart لحصة كل region من الإيرادات.
# 4. بدّل LinearRegression بـ Ridge من sklearn وقارن الـ R².
# 5. متقدم: اجعل النموذج يتوقع الإيراد من (index + شهر السنة)
#    كميزتين بدل index وحده (feature engineering).
# ============================================================


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    raw = generate_raw_data(OUT_DIR / "raw_sales.csv")
    df = load_and_clean(raw)
    monthly = analyze(df)
    plot_all(df)
    model_monthly(monthly)
    section("🎓 REPORT")
    print(f"rows analyzed : {len(df)}")
    print(f"total revenue : {df['revenue'].sum():,.0f}$")
    print(f"charts        : 4 PNG in {OUT_DIR.name}/")
    print("✅ pipeline: generate → clean → analyze → plot → model")


if __name__ == "__main__":
    main()
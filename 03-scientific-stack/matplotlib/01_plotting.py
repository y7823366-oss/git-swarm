# ============================================================
# MATPLOTLIB 01 — PLOTTING
# ============================================================
# الخطوط والأعمدة والتشتت والمدرجات مع الواجهة OO (الأوضح).
# التنسيق: عناوين، ألوان، grid، legend. وsubplots للوحات متعددة.
# القاعدة الذهبية: savefig بدل show() حتى لا يتوقف السكربت.
# ============================================================
from pathlib import Path

import matplotlib
matplotlib.use("Agg")               # backend بدون نافذة (للخوادم/CI)
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).parent / "plots"


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def make_data():
    rng = np.random.default_rng(42)
    epochs = np.arange(1, 51)
    loss = 3.0 * np.exp(-0.08 * epochs) + 0.1 + rng.normal(0, 0.05, 50)
    acc = 1 - loss / 3.2 + rng.normal(0, 0.02, 50)
    return epochs, loss, acc, rng


def line_plot() -> Path:
    section("1. LINE PLOT | الخطوط")

    epochs, loss, acc, _ = make_data()
    fig, ax = plt.subplots(figsize=(8, 4.5))    # واجهة OO: fig + ax
    ax.plot(epochs, loss, label="train loss", color="#e74c3c", lw=2)
    ax.plot(epochs, acc, label="accuracy", color="#3498db", ls="--")

    ax.set_title("Training Curves")             # التنسيق
    ax.set_xlabel("epoch")
    ax.set_ylabel("value")
    ax.grid(alpha=0.3)
    ax.legend()

    path = OUT_DIR / "01_line.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)                  # حفظ PNG بدل show()
    plt.close(fig)                              # تحرير الذاكرة
    print("saved ->", path)
    return path


def bar_scatter() -> tuple[Path, Path]:
    section("2. BAR & SCATTER | الأعمدة والتشتت")

    rng = np.random.default_rng(7)
    models = ["tiny", "small", "base"]
    scores = [58.2, 71.4, 86.9]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(models, scores, color=["#95a5a6", "#f39c12", "#27ae60"])
    ax.bar_label(bars, fmt="%.1f")              # أرقام فوق الأعمدة
    ax.set_title("Benchmark by Model")
    ax.set_ylim(0, 100)
    p1 = OUT_DIR / "02_bar.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=120)

    # scatter: علاقة بين متغيرين (حجم النقطة = متغير ثالث)
    x = rng.normal(0, 1, 120)
    y = 0.8 * x + rng.normal(0, 0.5, 120)
    sizes = np.abs(x) * 40 + 10
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.scatter(x, y, s=sizes, alpha=0.6, c=y, cmap="viridis", edgecolors="k")
    ax2.set_title("Tokens vs Loss (size & color = magnitude)")
    ax2.set_xlabel("log tokens")
    ax2.set_ylabel("loss")
    ax2.colorbar = fig2.colorbar(ax2.collections[0], ax2)
    p2 = OUT_DIR / "03_scatter.png"
    fig2.tight_layout()
    fig2.savefig(p2, dpi=120)
    plt.close(fig); plt.close(fig2)
    print("saved ->", p1, "and", p2)
    return p1, p2


def histogram() -> Path:
    section("3. HISTOGRAM | المدرجات")

    rng = np.random.default_rng(3)
    samples_a = rng.normal(0, 1, 5000)      # توزيع نموذج
    samples_b = rng.normal(0.6, 1.3, 5000) # نموذج آخر

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(samples_a, bins=40, alpha=0.6, label="model A", color="#3498db")
    ax.hist(samples_b, bins=40, alpha=0.6, label="model B", color="#e67e22")
    ax.axvline(samples_a.mean(), color="#3498db", ls=":")
    ax.axvline(samples_b.mean(), color="#e67e22", ls=":")
    ax.set_title("Distributions of Predicted Logits")
    ax.legend()
    path = OUT_DIR / "04_histogram.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved ->", path)
    return path


def subplots_dashboard() -> Path:
    section("4. SUBPLOTS | لوحة متعددة")

    epochs, loss, acc, rng = make_data()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))   # شبكة 2×2
    fig.suptitle("ML Dashboard")

    axes[0, 0].plot(epochs, loss, color="#e74c3c")
    axes[0, 0].set_title("Loss")

    axes[0, 1].plot(epochs, acc, color="#27ae60")
    axes[0, 1].set_title("Accuracy")

    axes[1, 0].scatter(loss, acc, s=15, alpha=0.7, c=epochs, cmap="plasma")
    axes[1, 0].set_title("Loss vs Accuracy")

    axes[1, 1].hist(rng.normal(loss.mean(), 0.3, 2000), bins=30,
                    color="#8e44ad")
    axes[1, 1].set_title("Final Loss Distribution")

    for ax in axes.ravel():
        ax.grid(alpha=0.3)

    path = OUT_DIR / "05_dashboard.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved ->", path)
    return path


def main() -> None:
    print("MATPLOTLIB 01 — PLOTTING")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line_plot()
    bar_scatter()
    histogram()
    subplots_dashboard()
    print("\n✔ All plots saved in:", OUT_DIR)


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1) أضف منحنى third: loss لدفعة ثانية (batch) بنفس الشكل
#    مع legend واضح وخط أفقي عند loss=0.5 (axhline).
#
# 2) حوّل مخطط الأعمدة إلى أعمدة أفقية (barh) مع ترتيب
#    تصاعدي حسب القيم.
#
# 3) ارسم heatmap بسيطاً لmatplotib.imshow لمصفوفة 10×10
#    عشوائية مع colorbar (تمهيد لرسوم attention لاحقاً!).
#
# 4) استخدم fig, axes = plt.subplots(1, 3) لرسم نفس المدرج
#    بثلاث قيم bins مختلفة (10، 50، 200) ولاحظ التمثيل.
#
# 5) احفظ كل الرسوم بـ dpi=300 في مجلد plots/hd/ وقارن حجم
#    الملفات مع dpi=120.
# ============================================================

if __name__ == "__main__":
    main()
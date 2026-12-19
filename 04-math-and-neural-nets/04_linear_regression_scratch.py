"""
04 — Linear Regression from Scratch (pure numpy).
# الرياضيات: أبسط نموذج + أبسط خسارة + أبسط محلّل (optimizer).
# النموذج: y_hat = X @ w + b. الخسارة: MSE. التدريب: w -= lr * dL/dw.
# كل خط في هذا الملف هو قالب حرفي لما ستفعله الشبكة في الملف 06
# و optimizer Adam/SGD في PyTorch — لكن هنا كل مشتقة معروفة يدويًا.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# 1) Synthetic data — بيانات اصطناعية بخط معروف + ضجيج
# --------------------------------------------------------------------------
# نعرف الحل الحقيقي (w=2.5, b=-1) لنقيس عليه. الضجيج gaussians —
# من الملف 03: 'المعطيات مبعثرة حول الخط كما حول المتوسط'.

def make_data(n=200, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3.0, 3.0, size=(n, 1))          # (n, 1): feature
    w_true, b_true = 2.5, -1.0
    y = (X @ np.array([[w_true]]) + b_true
         + rng.normal(0, 0.5, size=n).reshape(-1, 1))   # شكل (n,1) دائماً
    return X, y, w_true, b_true


# --------------------------------------------------------------------------
# 2) Model + MSE loss — النموذج والخسارة
# --------------------------------------------------------------------------
# MSE = mean((y_hat - y)^2). المشتقتان (hand-derived, chain rule من ملف 02):
#   dL/db  = 2 * mean(y_hat - y)
#   dL/dw  = 2 * mean((y_hat - y) * X)     <- لاحظ دور X: transpose!

def forward(X, w, b):
    return X @ w + b


def mse_loss(y_hat, y):
    diff = y_hat - y
    return float(np.mean(diff ** 2)), diff


def backward(X, diff):
    n = len(X)
    dw = 2.0 * (X.T @ diff) / n      # (1, n) @ (n, 1) -> (1, 1)
    db = 2.0 * np.mean(diff)
    return dw, db


# --------------------------------------------------------------------------
# 3) Gradient descent loop — حلقة التدريب
# --------------------------------------------------------------------------
# خطوة واحدة: قدّم للأمام، احسب الخسارة، احسب المشتقات، حرّك المعاملات.
# نطبع الخسارة كل فترة (training curve نصية) لنرى الانحدار.

def train(X, y, lr=0.1, steps=200):
    rng = np.random.RandomState(1)
    w = rng.randn(1, 1) * 0.1        # small random init (near-zero = safe zone)
    b = 0.0
    history = []
    for t in range(steps):
        y_hat = forward(X, w, b)                       # forward
        loss, diff = mse_loss(y_hat, y)                # loss
        dw, db = backward(X, diff)                     # backward (by hand!)
        w -= lr * dw                                   # update: ضد الـ gradient
        b -= lr * db
        history.append(loss)
    return w.ravel()[0], b, history


def print_curve(history, every=20):
    """Text training curve — كل سطر = خسارة عند لحظة ما."""
    peak = max(history)
    for t in range(0, len(history), every):
        loss = history[t]
        bar_len = int(40 * loss / peak) if peak > 0 else 0
        print(f"step {t:4d} | loss {loss:8.4f} | {'#' * max(bar_len, 1)}")
    print(f"step {len(history)-1:4d} | loss {history[-1]:8.4f} | final")


# --------------------------------------------------------------------------
# 4) Verify against sklearn — التحقق (اختياري: pip install scikit-learn)
# --------------------------------------------------------------------------

def verify_with_sklearn(X, y, w, b):
    try:
        from sklearn.linear_model import LinearRegression
    except ImportError:
        print("sklearn not installed — skipping verification (pip install scikit-learn).")
        return
    model = LinearRegression().fit(X, y.ravel())   # y كمتجه 1D
    print(f"scratch : w = {w:+.4f}  b = {b:+.4f}")
    print(f"sklearn : w = {model.coef_[0]:+.4f}  b = {model.intercept_:+.4f}")
    match = np.isclose(w, model.coef_[0], atol=0.05) and np.isclose(b, model.intercept_, atol=0.05)
    print("close enough? ", match, " <- different optimization paths, same optimum")


def main():
    X, y, w_true, b_true = make_data()

    section("1) DATA")
    print(f"X: {X.shape}   y: {y.shape}   truth: w={w_true}, b={b_true}, noise σ=0.5")
    print("first 3 rows:\n", np.round(np.hstack([X[:3], y[:3]]), 3))

    section("2) TRAINING (numpy only, gradients by hand)")
    w, b, history = train(X, y, lr=0.1, steps=200)
    print_curve(history, every=20)

    section("3) RESULT")
    print(f"learned : w = {w:.4f}  b = {b:.4f}")
    print(f"truth   : w = {w_true:.4f}  b = {b_true:.4f}")
    final_loss = history[-1]
    print(f"final MSE = {final_loss:.4f} ≈ σ² = {0.5**2}  <- noise floor: لا خطأكش أقل")

    section("4) VERIFY vs SKLEARN (optional)")
    verify_with_sklearn(X, y, w, b)

    # lr experiments: نفس الحلقة، ثلاث سرعات — شاهدها بنفسك
    section("5) LEARNING RATE MATTERS")
    for lr in (0.01, 0.1, 1.0):
        _, _, hist = train(X, y, lr=lr, steps=200)
        print(f"lr={lr:5.2f} -> final loss {hist[-1]:8.4f}"
              + ("   <- too slow" if lr == 0.01 else
                 "   <- just right" if lr == 0.1 else
                 "   <- oscillating/diverging" if lr == 1.0 else ""))

    print("\nDone. forward -> loss -> backward -> update. This IS the training loop.\n")


# 🏋️ EXERCISES
# 1) شغّل lr=1.5 ولاحظ التذبذب، ثم أثبت رياضيًا: خط超过约 2/J_max
#    (J_max أكبر eigenvalue لهسيان X^T X / n) يتباعد الـ GD.
# 2) أضف momentum: v = 0.9*v + dw ; w -= lr*v — هل يستقر عند lr=1.0؟
# 3) ولّد بيانات خط مستقيم حقيقي بلا ضجيج وقس عدد الخطوات حتى MSE < 1e-6
#    لكل lr في [0.001 ... 1.0]: ارسم/اطبع منحنى التقارب.
# 4) احسب المشتقات عدديًا (ملف 02) وقارنها بـ backward اليدوية عند
#    w,b عشوائيين — تحقق أنهما متطابقتان.
# 5) نفّذ Normal Equation: w = (X^T X)^-1 X^T y وقارن بالحل المتعلم.
#    متى يكون التحليلي أفضل ومتى يكون GD؟

if __name__ == "__main__":
    main()
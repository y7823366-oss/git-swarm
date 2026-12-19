"""
05 — Logistic Regression from Scratch (pure numpy).
# الرياضيات: نفس دورة الملف 04 لكن للتصنيف. الطبقة الجديدة الوحيدة:
# sigmoid تحوّل رقمًا إلى احتمال، و cross-entropy (ملف 03) تقيس الخطأ.
# المفاجأة الجميلة: مشتقة sigmoid تحت cross-entropy تتبسط إلى
# (p - y) * X — نفس بساطة MSE. لهذا الاثنان تزاوجا في كل التصنيف.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# 1) Synthetic 2-class data — حلزونان من نقاط في مستوى
# --------------------------------------------------------------------------
# الفكرة: كلاس حول (-1,-1) وكلاس حول (1,1) — القرار الخطي يفصلهما.
# logistic regression تبحث عن الخط الفاصل: w·x + b = 0.

def make_data(n=300, seed=7):
    rng = np.random.RandomState(seed)
    half = n // 2
    c0 = rng.normal([-1.0, -1.0], 0.6, size=(half, 2))
    c1 = rng.normal([ 1.0,  1.0], 0.6, size=(n - half, 2))
    X = np.vstack([c0, c1])
    y = np.hstack([np.zeros(half), np.ones(n - half)])   # labels 0/1
    # shuffle
    perm = rng.permutation(n)
    return X[perm], y[perm]


# --------------------------------------------------------------------------
# 2) Sigmoid + cross-entropy — القطعتان الجديدتان
# --------------------------------------------------------------------------
# sigmoid(z) = 1 / (1 + e^-z): ضغطة زناد تنقل (-inf, inf) إلى (0, 1).
# stability: clip مثل softmax-stability من ملف 03.
# CE(p, y) = -[y log p + (1-y) log(1-p)]

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def cross_entropy(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# --------------------------------------------------------------------------
# 3) Forward / backward / update — التدريب
# --------------------------------------------------------------------------
# Derivation (chain rule من ملف 02):
#   z = X@w + b ; p = sigmoid(z) ; L = CE(p, y)
#   dL/dz = p - y                      <- THE beautiful simplification
#   dL/dw = X.T @ (p - y) / n ; dL/db = mean(p - y)
# نفس بنية الملف 04 حرفيًا: فقط forward تغيّرت.

def train(X, y, lr=0.1, steps=1000):
    n, d = X.shape
    rng = np.random.RandomState(0)
    w = rng.randn(d) * 0.1
    b = 0.0
    history = []
    for t in range(steps):
        p = sigmoid(X @ w + b)                 # forward
        loss = cross_entropy(p, y)             # loss
        err = p - y                            # backward (dL/dz)
        dw = X.T @ err / n
        db = np.mean(err)
        w -= lr * dw                           # update
        b -= lr * db
        history.append(loss)
    return w, b, history


def accuracy(X, y, w, b):
    p = sigmoid(X @ w + b)
    preds = (p >= 0.5).astype(int)
    return float(np.mean(preds == y))


def main():
    X, y = make_data()

    section("1) DATA")
    print(f"X: {X.shape}  classes: 0={int((y==0).sum())}  1={int((y==1).sum())}")
    print("first 5 rows:\n", np.round(np.hstack([X[:5], y[:5, None]]), 2))

    section("2) SIGMOID SANITY")
    for z in (-5, -1, 0, 1, 5):
        print(f"sigmoid({z:+d}) = {sigmoid(z):.4f}")
    print("0 -> 0.5 exactly: the decision boundary sits at z = 0")

    section("3) TRAINING")
    w, b, history = train(X, y, lr=0.5, steps=1000)
    every = 100
    for t in range(0, len(history), every):
        loss = history[t]
        bar = int(50 * loss / history[0])
        print(f"step {t:4d} | CE {loss:.4f} | {'#' * max(bar, 1)}")
    print(f"step {len(history)-1:4d} | CE {history[-1]:.4f} | final")

    section("4) EVALUATION")
    print(f"w = {np.round(w, 3)}  b = {b:.3f}")
    print(f"train accuracy = {accuracy(X, y, w, b):.4f}")
    # decision boundary line: w·x + b = 0  ->  x2 = -(w0*x1 + b)/w1
    xs = np.linspace(-2.5, 2.5, 9)
    line = -(w[0] * xs + b) / w[1]
    print("boundary x2 = -(w0*x1 + b)/w1 ; sample points along it:")
    print(np.round(np.stack([xs, line], axis=1)[:4], 2), " ... diagonal between the clouds")

    section("5) VERIFY vs SKLEARN (optional)")
    try:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression().fit(X, y)
        print(f"scratch : w = {np.round(w, 3)}  b = {b:+.3f}  acc = {accuracy(X, y, w, b):.3f}")
        print(f"sklearn : w = {np.round(model.coef_[0], 3)}  b = {model.intercept_[0]:+.3f}"
              f"  acc = {model.score(X, y):.3f}")
        print("directions match (up to scale)?",
              np.allclose(np.arccos(w / np.linalg.norm(w) * np.sign(w @ model.coef_[0])),
                          np.arccos(model.coef_[0][0] / np.linalg.norm(model.coef_[0])), atol=0.3))
    except ImportError:
        print("sklearn not installed — optional (pip install scikit-learn).")

    # lr sweep: نفس الدرس من الملف 04
    section("6) LEARNING RATE MATTERS")
    for lr in (0.05, 0.5, 3.0):
        _, _, hist = train(X, y, lr=lr, steps=1000)
        print(f"lr={lr:5.2f} -> final CE {hist[-1]:.4f}")

    print("\nDone. sigmoid + CE + GD: a classifier you can read line by line.\n")


# 🏋️ EXERCISES
# 1) برهن (على ورق + numverify) أن dL/dz = p - y بالتعويض الكامل
#    L = -[y log p + (1-y) log(1-p)] و p = sigmoid(z).
# 2) ولّد بيانات غير خطية (حلزون حول بعض — concentric circles):
#    لماذا تفشل logistic regression؟ وماذا تحتاج؟ (تلميح: الملف 06)
# 3) أضف mini-batch GD: اخلط البيانات وكل 32 عينة في دفعة، وقس الفرق
#    في شكل منحنى الخسارة مقابل batch كامل.
# 4) نفّذ L2 regularization: أضف 0.5*lam*||w||^2 للخسارة و lam*w للمشتقة،
#    ولاحظ انكماش ||w|| مع lam=0.1.
# 5) قس accuracy على تقسيم train/test (80/20 بـ RandomState) بدل
#    الاختبار على نفس بيانات التدريب.

if __name__ == "__main__":
    main()
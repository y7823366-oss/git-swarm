"""
06 — A Neural Network from Scratch (pure numpy, hand-written backprop).
# الرياضيات: هنا تلتقي كل الملفات: مصفوفات (01)، chain rule (02)،
# softmax + cross-entropy (03)، وحلقة GD (04, 05).
# الشبكة: input(2) -> hidden(h, ReLU) -> output. الـ backprop مكتوب يدويًا
# سطرًا سطرًا — هذا هو 'الغطاء' الذي سيخفيه PyTorch لاحقًا.
# ندرّب على XOR ثم على بيانات circles غير الخطية (التي عجزت عنها 05).
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# 1) The network — طبقتان خطيتان + ReLU
# --------------------------------------------------------------------------
# ReLU(z) = max(0, z): مشتقتها 1 إن z>0 و 0 غير ذلك — البوابة التي
# تصنع اللاتخطية. بدونها 3 طبقات خطية = طبقة واحدة (جبر خطي من ملف 01).

class SmallNet:
    """2 -> H -> n_out feedforward net with ReLU and softmax output."""

    def __init__(self, d_in, h, d_out, seed=0):
        rng = np.random.RandomState(seed)
        # He-ish init: std = 1/sqrt(fan_in) — keeps signal variance stable
        self.W1 = rng.randn(d_in, h) / np.sqrt(d_in)
        self.b1 = np.zeros(h)
        self.W2 = rng.randn(h, d_out) / np.sqrt(h)
        self.b2 = np.zeros(d_out)

    def forward(self, X):
        """Cache intermediates for the backward pass."""
        self.X = X
        self.Z1 = X @ self.W1 + self.b1      # (n, h)
        self.A1 = np.maximum(0, self.Z1)     # ReLU
        self.Z2 = self.A1 @ self.W2 + self.b2  # logits (n, d_out)
        self.P = softmax(self.Z2)            # probabilities
        return self.P

    def backward(self, one_hot):
        """Hand-written backprop: output layer first, then hidden."""
        n = len(self.X)
        # output layer: dL/dZ2 = P - y  (softmax + CE combo, like file 05)
        dZ2 = self.P - one_hot                       # (n, d_out)
        self.gW2 = self.A1.T @ dZ2 / n               # (h, d_out)
        self.gb2 = dZ2.mean(axis=0)
        # ReLU gate: pass gradient where A1 fired, zero it elsewhere
        dA1 = dZ2 @ self.W2.T                        # (n, h)
        dZ1 = dA1 * (self.Z1 > 0)                    # ReLU derivative mask
        self.gW1 = self.X.T @ dZ1 / n
        self.gb1 = dZ1.mean(axis=0)
        # hidden layer params are done: walk one more layer left only if we had one.

    def params(self):
        return [("W1", self.W1, "gW1"), ("b1", self.b1, "gb1"),
                ("W2", self.W2, "gW2"), ("b2", self.b2, "gb2")]

    def step(self, lr):
        """SGD update: every parameter minus lr times its gradient."""
        for _, p, gname in self.params():
            p -= lr * getattr(self, gname)
        # NOTE: += / -= on arrays mutate in place — W1 etc. updated directly.


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def one_hot(labels, k):
    oh = np.zeros((len(labels), k))
    oh[np.arange(len(labels)), labels] = 1.0
    return oh


def train(net, X, y, lr=0.5, steps=3000, every=500, verbose=True):
    oh = one_hot(y, y.max() + 1 if y.max() > 1 else 2)
    for t in range(steps):
        P = net.forward(X)
        loss = float(-np.mean(np.log(net.P[np.arange(len(y)), y] + 1e-12)))
        net.backward(oh)
        net.step(lr)
        if verbose and (t % every == 0 or t == steps - 1):
            acc = float(np.mean(np.argmax(net.P, axis=1) == y))
            print(f"step {t:5d} | CE {loss:.4f} | acc {acc:.3f}")
    return net


# --------------------------------------------------------------------------
# 2) Datasets: XOR (the classic) and circles (the one file 05 couldn't do)
# --------------------------------------------------------------------------

def xor_data(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 2, size=(4, 2)).astype(float)
    y = np.array([0, 1, 1, 0])            # parity: 0^0=0, 0^1=1, 1^0=1, 1^1=0
    return X, y


def circles_data(n=400, seed=3):
    """Class 1 inside a small circle, class 0 in a ring — needs curvature!"""
    rng = np.random.RandomState(seed)
    half = n // 2
    # class 0: ring at radius ~2 with noise
    ang = rng.uniform(0, 2 * np.pi, half)
    r = 2.0 + rng.normal(0, 0.25, half)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
    # class 1: blob near origin
    blob = rng.normal(0, 0.6, size=(n - half, 2))
    X = np.vstack([ring, blob])
    y = np.hstack([np.zeros(half), np.ones(n - half)]).astype(int)
    perm = rng.permutation(n)
    return X[perm], y[perm]


def grad_check(net, X, y, h=1e-5):
    """Numerical gradient of the loss vs hand-written backprop (file 02!)."""
    net.forward(X)
    P = net.P
    loss = lambda: -np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))
    max_err = 0.0
    for name, W, gname in net.params():
        num = np.zeros_like(W)
        it = np.nditer(W, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = W[idx]
            W[idx] = old + h; lp = loss()
            W[idx] = old - h; lm = loss()
            W[idx] = old
            num[idx] = (lp - lm) / (2 * h)
            it.iternext()
        err = np.max(np.abs(num - getattr(net, gname)))
        max_err = max(max_err, err)
        print(f"  {name}: max |numerical - backprop| = {err:.2e}")
    return max_err


def main():
    section("1) XOR — THE HELLO WORLD OF NON-LINEARITY")
    X, y = xor_data()
    print("XOR data:"); print(np.hstack([X, y[:, None]]))
    print("linearly inseparable — a line cannot split parity classes.")
    net = SmallNet(2, 4, 2, seed=0)
    net = train(net, X, y, lr=0.5, steps=4000, every=800)
    print("predictions:\n", np.round(net.P, 3))
    print("argmax:", np.argmax(net.P, axis=1), " target:", y)

    section("2) GRADIENT CHECK (numerical vs backprop)")
    print("max error:")
    grad_check(net, X, y)

    section("3) CIRCLES — where linear regression failed")
    Xc, yc = circles_data()
    print(f"data: {Xc.shape}, class 0 = ring, class 1 = center blob")
    net2 = SmallNet(2, 16, 2, seed=1)
    net2 = train(net2, Xc, yc, lr=0.3, steps=2000, every=400)
    acc = float(np.mean(np.argmax(net2.P, axis=1) == yc))
    print(f"final accuracy = {acc:.3f}  <- ReLU bends space; a line cannot")

    # text picture: طبعة مصغرة لأفق القرار
    section("4) DECISION MAP (text)")
    grid = np.stack(np.meshgrid(np.linspace(-3, 3, 30),
                                np.linspace(-3, 3, 30)), axis=-1).reshape(-1, 2)
    preds = np.argmax(net2.forward(grid), axis=1).reshape(30, 30)
    for row in preds:
        print("".join("O" if v == 0 else "." for v in row))

    print("\nDone. forward / loss / backward / update — the loop of every deep net.\n")


# 🏋️ EXERCISES
# 1) استبدل ReLU بـ sigmoid أو tanh: قارن الدقة وسرعة التقارب على circles.
#    (تذكر مشتقة tanh = 1 - a^2 — تحتاج تعديل سطر mask واحدًا)
# 2) زد الشبكة إلى 3 طبقات: غيّر forward/backprop لتتمر السلسلة عبر 3
#    عوامل (ملف 02). هل تحتاج seed مختلفًا؟
# 3) غيّر التهيئة إلى W = randn * 1.0 (بدون 1/sqrt(fan)): راقب الخسارة
#    الأولى — لماذا تنفجر أو تختنق الشبكة؟
# 4) نفّذ mini-batch: اخلط circles وكل 32 عينة لكل خطوة. هل ينعم المنحنى؟
# 5) أضف early stopping على تقسيم test واستخرج عدد طبقات hidden h الأمثل
#    (جرّب h في {2, 4, 8, 32}) — راقب overfitting على XOR بـ 4 نقاط فقط.

if __name__ == "__main__":
    main()
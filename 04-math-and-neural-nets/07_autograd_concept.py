"""
07 — A Tiny Autograd Engine: reverse-mode differentiation.
# الرياضيات: في الملف 06 كتبتَ الـ backprop يدويًا. الآن نكتب الآلة
# التي تفعلها نيابة عنك: كل عملية (جمع، ضرب، قوة) تسجّل نفسها في رسم بياني،
# و backward() يمشي على الرسم بالمقلوب (topological order) ويوزّع الـ
# gradients بقاعدة السلسلة. هذه حرفيًا الفكرة التي فوقها PyTorch.
# التحقق: كل gradient هنا يُقارن بالمشتقة العددية من ملف 02.
"""

import numpy as np


# --------------------------------------------------------------------------
# The Value node — عقدة في رسم الاشتقاق
# --------------------------------------------------------------------------

class Value:
    """A scalar with a tape: records how it was built, diffs itself backward."""

    def __init__(self, data, children=(), _op="", _local_grad=None):
        self.data = float(data)
        self.children = list(children)          # inputs on the graph
        self._op = _op                          # which op produced me
        self._local_grad = _local_grad          # d(self)/d(child) closure
        self.grad = 0.0                         # filled by backward()
        self._backward = lambda: None           # filled by each op

    # -- printing -----------------------------------------------------------
    def __repr__(self):
        return f"Value({self.data:.6f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1 ; /db = 1 — gradient flows to both parents
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(a*b)/da = b ; /db = a — the parents swap roles
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other):   # يدعم  2 * value  (عدد × Value)
        return self.__mul__(other)

    def __rsub__(self, other):   # يدعم  10 - value
        return Value(other).__sub__(self)

    def __radd__(self, other):
        return self.__add__(other)

    def __rtruediv__(self, other):
        return Value(other).__truediv__(self)

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data - other.data, (self, other), "-")

        def _backward():
            # d(a-b)/da = 1 ; /db = -1
            self.grad += out.grad
            other.grad += -out.grad
        out._backward = _backward
        return out

    def __pow__(self, p):
        out = Value(self.data ** p, (self,), f"**{p}")

        def _backward():
            # d(x^p)/dx = p * x^(p-1)
            self.grad += p * self.data ** (p - 1) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1.0

    # -- the engine itself ---------------------------------------------------
    def _topo_sort(self):
        """Depth-first walk from output back to leaves, then reverse."""
        order, seen = [], set()

        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for child in v.children:
                    visit(child)
                order.append(v)          # children first (post-order)
        visit(self)
        return reversed(order)           # now: leaves first, output last

    def backward(self):
        """Reverse-mode pass: seed d(output)/d(output) = 1, walk backwards."""
        self.grad = 1.0
        for v in self._topo_sort():
            v._backward()                # each node pushes its share down
        return self

    def __str__(self):
        return f"{self.data:.6f}"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def numerical_grad(build_fn, x, h=1e-6):
    """Central difference (file 02) — our referee for every autograd answer."""
    return (float(build_fn(x + h)) - float(build_fn(x - h))) / (2 * h)


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# Demos
# --------------------------------------------------------------------------

def demo_basic_graph():
    section("1) A SMALL GRAPH:  loss = (a*b + c)**2")

    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    e = a * b            # e = -6
    f = e + c            # f = 4
    loss = f ** 2        # loss = 16
    loss.backward()

    print(f"loss = {loss.data}")
    print(f"d loss/da = {a.grad:.3f}  (analytic: 2f*b = {2*4*-3})")
    print(f"d loss/db = {b.grad:.3f}  (analytic: 2f*a = {2*4*2})")
    print(f"d loss/dc = {c.grad:.3f}  (analytic: 2f   = {2*4})")
    assert np.isclose([a.grad, b.grad, c.grad], [2*4*-3, 2*4*2, 2*4]).all()
    print("topo order size:", len(list(loss._topo_sort())),
          "nodes visited, all in reverse topological order")


def demo_shared_variable():
    section("2) SHARED VARIABLE:  (a + a) * a — gradients must ADD")

    a = Value(2.0)
    out = (a + a) * a
    out.backward()
    print(f"a used twice, grad = {a.grad}  (analytic d(2a^2)/da = 4a = 8)")
    # هذا هو سبب وجود residual connections في LLM: المخرج يتفرع
    # ويعود — والـ tape يجمع مساهمات الـ gradient من كل مسار.


def demo_gradient_check():
    section("3) GRADIENT CHECK vs NUMERICAL (the referee)")

    rng = np.random.RandomState(0)
    cases = [
        ("loss = x^3 - 2x",        lambda x: (x ** 3 - 2 * x)),
        ("loss = sin-ish poly",    lambda x: (x * x * x + 4 * x + 1)),
        ("loss = (x+1)*(x-2)^2",   lambda x: (x + 1) * (x - 2) ** 2),
    ]
    for name, build in cases:
        for x0 in (-1.7, 0.3, 2.2):
            # build autograd version
            xv = Value(x0)
            out = build(xv)
            out.backward()
            # build numerical version
            num = numerical_grad(lambda x: float(build(Value(x)).data), x0)
            ok = np.isclose(xv.grad, num, atol=1e-5)
            print(f"{name:26s} x={x0:+4.1f}  autograd={xv.grad:+10.5f}  "
                  f"numerical={num:+10.5f}  {'OK' if ok else 'MISMATCH'}")


def demo_tiny_regression():
    section("4) AUTODGR-POWERED REGRESSION (the payoff)")
    print("loss = mean((w*x - y)^2), trained by GD where w's gradient\n"
          "comes from the engine, not from our algebra.\n")

    rng = np.random.RandomState(1)
    xs = rng.uniform(-3, 3, 50)
    ys = 2.5 * xs - 1.0 + rng.normal(0, 0.3, 50)   # truth: w=2.5, b=-1

    w = Value(0.1)
    b = Value(0.0)
    lr, steps = 0.3, 300
    for t in range(steps):
        # rebuild the graph EVERY step (exactly what PyTorch does each
        # iteration: the tape is dynamic, not static)
        preds = [w * xi + b for xi in xs]
        loss = sum(((p - yi) ** 2) / 50.0 for p, yi in zip(preds, ys))
        w.grad = b.grad = 0.0            # zero grads (PyTorch: optimizer.zero_grad)
        loss.backward()                  # the engine does backward — we didn't!
        with np.errstate(all="ignore"):  # detach: plain float update
            w.data -= lr * w.grad
            b.data -= lr * b.grad

    print(f"learned  w = {w.data:.4f}  b = {b.data:.4f}")
    print(f"truth    w = 2.5     b = -1.0")
    print(f"final loss = {float(loss.data):.5f} ≈ noise variance 0.09")
    print("\nThis loop is torch.autograd + nn.Module in miniature:")
    print("  forward (build graph) -> loss.backward() -> w -= lr*w.grad")


def main():
    demo_basic_graph()
    demo_shared_variable()
    demo_gradient_check()
    demo_tiny_regression()
    print("\nDone. You now own a (tiny) autograd. Module 05: torch.nn does this.\n")


# 🏋️ EXERCISES
# 1) أضف عمليتين: __sub__ (باستخدام __neg__ الموجودة) و exp() مع مشتقتها
#    d(e^x)/dx = e^x — وتحقق بالـ gradient checker.
# 2) أضف tanh(x) = (e^2x - 1)/(e^2x + 1) مركّبًا من العمليات الموجودة
#    فقط (بدون مشتقة جديدة) — هل تعمل؟ اختبرها.
# 3) ولّد دالة عشوائية: 5 عمليات على Value(1.5) وقارن grad العددي.
#    كم عقدة في الرسم؟
# 4) في demo 4: ماذا يحدث لو نسيت w.grad = 0.0 قبل backward كل خطوة؟
#    (تلميح: تراكم الـ gradients — لماذا يفجّر التدريب؟)
# 5) وسّع Value ليقبل متجهات numpy (tensor صغير) واجعل backward يبثّ
#    (broadcast) الـ grad للخلف — نصف طريقك لفهم tensor.autograd في PyTorch.

if __name__ == "__main__":
    main()
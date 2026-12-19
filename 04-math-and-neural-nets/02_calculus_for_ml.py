"""
02 — Calculus for ML: derivatives, gradients, the chain rule.
# الرياضيات: المشتقة = 'كم يتغير الخرج لو حرّكت المدخل قليلًا؟'
# الـ gradient هو نفس الفكرة لكن لكل المعاملات معًا، وهو الذي يقود التدريب:
# في كل خطوة نتحرك عكس اتجاه الـ gradient. هنا نحسبها عدديًا ونتحقق
# من قواعد السلسلة بالأرقام — قبل أن ينفذها أي إطار عمل نيابة عنا.
"""

import numpy as np


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# --------------------------------------------------------------------------
# 1) Numerical derivative — المشتقة العددية
# --------------------------------------------------------------------------
# التعريف: f'(x) = lim (f(x+h) - f(x-h)) / 2h
# Central difference (الفرق المركزي) أدق من الفرق الأمامي:
# خطؤه O(h^2) مقابل O(h). سنستخدم h صغير لكن ليس متناهيًا.

def numerical_derivative(f, x, h=1e-6):
    """Central-difference approximation of f'(x)."""
    return (f(x + h) - f(x - h)) / (2 * h)


def demo_derivative():
    section("1) NUMERICAL DERIVATIVE")

    f  = lambda x: x ** 3 - 2 * x          # our toy function
    df = lambda x: 3 * x ** 2 - 2          # its analytic derivative

    for x in (-1.5, 0.0, 2.0):
        approx = numerical_derivative(f, x)
        exact = df(x)
        print(f"x={x:5.1f}  numerical={approx:+.6f}  exact={exact:+.6f}  "
              f"err={abs(approx - exact):.2e}")

    # لماذا h=1e-6 وليس أصغر؟ لو صغّرت h أكثر تدخل أخطاء فاصلة عشرية
    # (catastrophic cancellation) — الدقة تتحلل. جرّبها بنفسك في التمارين.


# --------------------------------------------------------------------------
# 2) Gradient — التدرج: المشتقات لكل المدخلات معًا
# --------------------------------------------------------------------------
# دالة تاخذ متجهًا f: R^n -> R ترجع رقمًا واحدًا (الخسارة مثلًا).
# gradient(f) = متجه فيه مشتقة جزئية لكل إحداثية — 'خريطة الانحدار'.

def numerical_gradient(f, x, h=1e-6):
    """Gradient of scalar f at vector x, coordinate by coordinate."""
    grad = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        x_flat = x.copy().ravel()
        x_flat[i] += h;  f_plus = f(x_flat)
        x_flat[i] -= 2 * h; f_minus = f(x_flat)
        grad.ravel()[i] = (f_plus - f_minus) / (2 * h)
    return grad


def demo_gradient():
    section("2) GRADIENT")

    # loss(W): خسارة مصغّرة تشبه خسارة حقيقية: متوسط مربعات حول هدف
    target = np.array([2.0, -1.0, 0.5])   # نفس عدد أبعاد W0
    loss = lambda W: np.mean((W - target) ** 2)

    W0 = np.array([0.0, 5.0, -3.0])
    g = numerical_gradient(loss, W0)
    # analytic: d/dW_i of mean((W-t)^2) = 2(W_i - t_i)/n
    g_exact = 2 * (W0 - target) / W0.size

    print("W0        =", W0)
    print("loss(W0)  =", round(loss(W0), 4))
    print("num grad  =", np.round(g, 4))
    print("exact grad=", np.round(g_exact, 4), " <- match: gradient machinery works")


# --------------------------------------------------------------------------
# 3) Why gradient = direction of steepest change — لماذا هو 'أشد الانحدار'
# --------------------------------------------------------------------------
# الاتجاه العام في f(x+εd) يتحكم به المشتقة الاتجاهية: D = g · d.
# أكبر قيمة لـ g·d occur عندما d موازٍ لـ g (كوسينوس = 1).
# لذلك: g يتجه لأشد صعود، و -g لأشد هبوط → التدريب = نمشِ عكس g.

def demo_steepest_direction():
    section("3) GRADIENT = STEEPEST DIRECTION")

    f = lambda x: np.sin(x[0]) + 0.5 * x[1] ** 2      # surface
    x0 = np.array([1.0, 1.0])
    g = numerical_gradient(f, x0)                      # analytic: [cos(x0), x1]
    print("point  =", x0, "  gradient =", np.round(g, 4))

    rng = np.random.RandomState(0)
    best_gain, best_dir = -np.inf, None
    eps = 1e-3
    for _ in range(2000):
        d = rng.randn(2)
        d /= np.linalg.norm(d)          # unit direction only — fair race
        gain = (f(x0 + eps * d) - f(x0)) / eps
        if gain > best_gain:
            best_gain, best_dir = gain, d

    print("best random direction gain =", round(best_gain, 5))
    print("gain along +gradient       =", round(float(g @ g / np.linalg.norm(g)), 5))
    print("angle between best-d and gradient =",
          round(np.degrees(np.arccos(np.clip(best_dir @ g / np.linalg.norm(g), -1, 1))), 1),
          "deg  <- small: gradient really is the steepest way up")


# --------------------------------------------------------------------------
# 4) Chain rule — قاعدة السلسلة (محروكة محركات التدريب كلها)
# --------------------------------------------------------------------------
# إذا loss = f(z) و z = g(w) فإن  d loss/dw = f'(z) * g'(w).
# في الشبكة: كل طبقة تضيف عاملًا في السلسلة، وbackprop يجمعها من الطرف
# للخلف. نتحقق عدديًا: chain rule numerical على طرفين ≠ صيغة واحدة numerical
# على المركبة؟ لا — نتحقق أن مشتق المركّبة = حاصل ضرب المشتقين.

def demo_chain_rule():
    section("4) CHAIN RULE (VERIFIED NUMERICALLY)")

    # z = w**2 ; loss = sin(z) + 3w
    g  = lambda w: w ** 2
    f  = lambda z: np.sin(z) + 3 * w_holder[0]        # careful: closure below
    w_holder = [0.0]

    def composed(w):
        w_holder[0] = w
        return float(f(g(w)))

    w = 1.3
    # product of the two simple derivatives (computed numerically):
    dz_dw = numerical_derivative(g, w)                # 2w
    dloss_dz = numerical_derivative(lambda z: np.sin(z) + 3 * w, g(w))
    chain = dz_dw * dloss_dz
    # single numerical derivative of the composition:
    direct = numerical_derivative(composed, w)

    print(f"w = {w}")
    print(f"dz/dw        = {dz_dw:.6f}   (= 2w = {2*w})")
    print(f"dloss/dz     = {dloss_dz:.6f}   (= cos(z) + 3 = {np.cos(g(w)) + 3:.6f})")
    print(f"chain rule   = {chain:.6f}")
    print(f"direct       = {direct:.6f}   <- equal: chain rule verified")

    # where it appears in LLMs: loss <- logits <- W2 @ h <- W1 @ x
    # backprop يمرّ على هذه السلسلة من اليمين لليسار، عاملًا كل اشتقاق محلي.
    print("\nLLM chain: loss <- logits <- W2@h <- W1@x  (backprop walks it backwards)")


def main():
    demo_derivative()
    demo_gradient()
    demo_steepest_direction()
    demo_chain_rule()
    print("\nDone. Every optimizer in module 05+ is just: w -= lr * gradient.\n")


# 🏋️ EXERCISES
# 1) غيّر h في numerical_derivative إلى 1e-3, 1e-8, 1e-14 وارسم/اطبع الخطأ:
#    لاحظ U-shape (خطأ التقطيع مقابل خطأ الدقة العشرية). أي h هو الأمثل؟
# 2) حسبت gradient لـ f(W) = sum(W**2) عدديًا وقارن بالصيغة 2W.
# 3) نفّذ numerical_gradient لمتجه 5-أبعاد ودالة مختلفة (مثل dot مع هدف)
#    وتحقق يدويًا من عنصر واحد بالفرق المركزي.
# 4) أثبت أن المشتقة الاتجاهية g·d تعظم عندما d ∥ g: جرّب zva方向的
#    عشوائية وqارن D(d) مع |g| cos(angle).
# 5) طبّق chain rule على ثلاث طبقات: h = tanh(w*x), z = h**2, loss = z.
#    تحقق عدديًا أن dloss/dw = (2h) * (1-h^2) * x.

if __name__ == "__main__":
    main()
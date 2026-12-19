# ============================================================================
# 07 - Decorators
# ============================================================================
# الدرس السابع: في بايثون الدالة = كائن أول (first-class) تُمرر وتُخزن.
# decorator = دالة تأخذ دالة وتعيد دالة معدّلة. نستخدمها في كل مكتبات
# LLMs: @torch.no_grad، @app.route، @property... فأتقنها الآن.
# ============================================================================

import functools
import time


# ============================================================================
# Part 1: Functions as objects
# ============================================================================
def shout(text: str) -> str:
    return text.upper() + "!"


def demo_functions_as_objects() -> None:
    print("=== Functions are objects ===")
    fn = shout                 # مرجع للدالة (بدون أقواس!)
    print(f"fn('hi')    → {fn('hi')}")
    print(f"type(shout) → {type(shout).__name__}")
    print(f"shout.name  → {shout.__name__}")

    operations = {"add": lambda a, b: a + b,
                  "mul": lambda a, b: a * b}   # دوال داخل dict
    print(f"operations['mul'](6, 7) → {operations['mul'](6, 7)}")


# ============================================================================
# Part 2: Closures — الأساس الذي يقوم عليه كل decorator
# ============================================================================
def make_counter(start: int = 0):
    """Closure: الدالة الداخلية 'تتذكر' متغيرات الدالة الخارجية."""
    count = start

    def counter() -> int:
        nonlocal count         # nonlocal: نكتب في متغير الأب لا ننشئ جديد
        count += 1
        return count

    return counter


def demo_closures() -> None:
    print("\n=== Closures ===")
    c1 = make_counter()
    c2 = make_counter(100)
    c1(); c1()
    print(f"c1 after 2 calls → {c1()}")   # 3
    print(f"c2 (separate!)   → {c2()}")   # 101 — كل closure حالة مستقلة


# ============================================================================
# Part 3: Writing a decorator
# ============================================================================
def timer(func):
    """Decorator: يلف الدالة ويقيس زمنها. wrapper يحل محل func."""
    @functools.wraps(func)              # يحافظ على __name__ و __doc__
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"  [timer] {func.__name__} took {elapsed:.4f}s")
        return result
    return wrapper


def repeat(times: int):
    """Parameterized decorator: decorator يعيد decorator (3 طبقات)."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for i in range(times):
                result = func(*args, **kwargs)
                print(f"  [repeat {i+1}/{times}] {result}")
            return result
        return wrapper
    return decorator


@timer
def slow_square(n: int) -> int:
    """Square with a nap."""
    time.sleep(0.05)
    return n * n


@repeat(times=2)
@timer
def greet(name: str) -> str:
    """Decorators stack from bottom up: @timer first, then @repeat."""
    return f"Hello, {name}!"


def demo_decorators() -> None:
    print("\n=== Decorators ===")
    print(f"@timer keeps metadata → {slow_square.__name__!r}")
    print(f"Result: {slow_square(9)}")

    print("\nStacked:")
    greet("Sara")

    # بدون @ هو نفسه:
    print(f"\nDesugar: greet == repeat(times=2)(timer(greet))")
    raw = repeat(times=1)(timer(greet))
    raw("Omar")


# ============================================================================
# Part 4: Stacking order + a class-based decorator
# ============================================================================
def logged(func):
    """أعلى المكدس = يُطبَّق أولًا على الواجهة، لكن الـ wrapper يلف من الداخل."""
    @functools.wraps(func)
    def wrapper(*a, **k):
        print(f"  [log] calling {func.__name__} args={a}")
        return func(*a, **k)
    return wrapper


@logged
@timer
def divide(a: int, b: int) -> float:
    return a / b


def demo_stacking() -> None:
    print("\n=== Stacking order ===")
    divide(10, 4)
    print("Outer (@logged) prints first, inner (@timer) around the real call.")


def main() -> None:
    print("######## 07 - DECORATORS ########\n")
    demo_functions_as_objects()
    demo_closures()
    demo_decorators()
    demo_stacking()
    print("\n✅ @decorator sugar for: f = decorator(f)")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب decorator باسم retry(times=3) يلتقط Exception ويعيد المحاولة
#    (اطبع رسالة لكل محاولة). جرّبه على دالة ترفع خطأ أول مرتين فقط.
#
# 2) اكتب decorator باسم cache بسيط يخزن النتائج في dict داخل الـ closure
#    (تذكر: هذا شكل memoization اليدوي — ما يفعله functools.lru_cache).
#
# 3) ما الفرق بين closure و nonlocal؟ احذف سطر nonlocal من make_counter
#    وشاهد الخطأ UnboundLocalError واقرأه.
#
# 4) لماذا نستخدم functools.wraps؟ احذفه واطبع slow_square.__name__
#    قبل/بعد — يجب أن يظهر 'wrapper' بدل 'slow_square' بدون wraps.
#
# 5) اكتب decorator class-based (كلاس فيه __call__) يسجل عدد مرات
#    استدعاء الدالة، واطبع stats بعد 5 استدعاءات.
# ============================================================================

if __name__ == "__main__":
    main()
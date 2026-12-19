# ============================================================================
# 09 - Type Hints (التلميحات النوعية)
# ============================================================================
# الدرس التاسع: annotations = توثيق قابل للقراءة الآلية. بايثون لا يفرضها
# وقت التشغيل، لكن mypy/pyright يفحصانها statically، و IDEs تكمل الكود.
# كل مكتبات LLMs الحديثة مكتوبة بـ type hints — هذا "لغة الوثائق الحية".
# ============================================================================

from typing import Optional, Union
from typing import Callable


# ============================================================================
# Part 1: Basic annotations
# ============================================================================
def area(width: float, height: float) -> float:
    """Parameters: float, return: float — توثيق + فحص mypy."""
    return width * height


def summarize(items: list[str]) -> tuple[int, str]:
    """list[str] وليس list — النوع الداخلي مهم (Python 3.9+)."""
    return len(items), ", ".join(items)


# Annotations مخزنة في الكائن نفسه:
print("Stored annotation →", area.__annotations__)


# ============================================================================
# Part 2: Optional / Union — القيم القابلة لـ None
# ============================================================================
def find_user(user_id: int, default: Optional[str] = None) -> str:
    """Optional[str] == Union[str, None] — قد تكون str أو None."""
    users = {1: "Ali", 2: "Sara"}
    if user_id in users:
        return users[user_id]
    if default is None:
        raise KeyError(f"No user {user_id}")
    return default


def parse(value: Union[int, str]) -> int:
    """Union: يقبل الاثنين. isinstance يحدد المسار."""
    if isinstance(value, str):
        return int(value)
    return value


def demo_optional() -> None:
    print("=== Optional / Union ===")
    print(f"find_user(2)        → {find_user(2)}")
    print(f"find_user(99, 'X')  → {find_user(99, 'X')}")
    try:
        find_user(99)
    except KeyError as e:
        print(f"find_user(99)       → KeyError {e}")
    print(f"parse('42')         → {parse('42')}")
    print(f"parse(7)            → {parse(7)}")


# ============================================================================
# Part 3: Generics — TypeVar (نوع يُمرر كمعامل)
# ============================================================================
from typing import TypeVar

T = TypeVar("T")          # T placeholder: T will be bound at call time


def first_element(items: list[T]) -> T | None:
    """Generic: first_element([1,2]) → int | None
             first_element(['a']) → str | None
    الـ TypeVar يحفظ الترابط بين نوع الإدخال والإخراج."""
    return items[0] if items else None


def pair_up(a: T, b: T) -> tuple[T, T]:
    """كلا المعاملين نفس النوع T — مضمون عند الاستدعاء."""
    return a, b


def demo_generics() -> None:
    print("\n=== Generics (TypeVar) ===")
    print(f"first_element([10, 20])   → {first_element([10, 20])}")
    print(f"first_element(['hi'])     → {first_element(['hi'])}")
    print(f"first_element([])         → {first_element([])}")
    print(f"pair_up(1, 2)             → {pair_up(1, 2)}")
    print(f"pair_up('a', 'b')         → {pair_up('a', 'b')}")
    # لو مررت pair_up(1, 'a') → mypy يعطي خطأ type!


# ============================================================================
# Part 4: Callable & practical patterns
# ============================================================================
def apply_twice(fn: Callable[[int], int], x: int) -> int:
    """Callable[[int], int] = دالة تأخذ int وتعيد int."""
    return fn(fn(x))


def demo_callable() -> None:
    print("\n=== Callable ===")
    print(f"apply_twice(lambda n: n*3, 2) → {apply_twice(lambda n: n * 3, 2)}")

    # نمط عملي: قائمة عمليات كلها بنفس signature
    ops: dict[str, Callable[[int, int], int]] = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
    }
    print(f"ops['sub'](10, 3) → {ops['sub'](10, 3)}")


def demo_mypy() -> None:
    print("\n=== mypy in real life ===")
    print("""
mypy = static type checker (لا يُنفَّذ مع بايثون — يفحص الكود):

    pip install mypy
    mypy 09_type_hints.py

أمثلة أخطاء يكتشفها:
    def area(w: float, h: float) -> float: ...
    area("3", 4)                → Error: str not float...

    def first(items: list[T]) -> T | None: ...
    x: int = first([])          → Error: None not int

ملاحظة: الـ hints اختيارية وقت التشغيل (runtime) —
لا ترفع خطأ إلا إذا فحصتَ أنت أو شغلتَ mypy.
""")


def main() -> None:
    print("######## 09 - TYPE HINTS ########\n")
    print(f"area(2.0, 3.0) → {area(2.0, 3.0)}")
    print(f"summarize(['a','b']) → {summarize(['a', 'b'])}")
    demo_optional()
    demo_generics()
    demo_callable()
    demo_mypy()
    print("✅ Hints = documentation the machine can read + IDE magic")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب دالة generic اسمها last(items: list[T]) -> T | None، ثم
#    جرّبها مع list of int و list of str.
#
# 2) أضف type hints كاملة لدالة average تقبل list of int OR list of
#    float وتعيد float (استخدم Union أو |).
#
# 3) ما الفرق بين Optional[str] و str | None؟ (إجابة: متطابقان دلاليًا
#    منذ 3.10، الأول أقدم). اكتبهما في دالة واحدة.
#
# 4) اكتب دالة map_all(fn: Callable[[T], R], items: list[T]) -> list[R]
#    تنفّذ fn على كل عنصر — بديل generic لـ list comprehension.
#
# 5) ثبّت mypy وشغّله على هذا الملف، ثم اكسر hintًا عمدًا (استدعِ
#    area("2", 3)) وشاهد رسالة الخطأ.
# ============================================================================

if __name__ == "__main__":
    main()
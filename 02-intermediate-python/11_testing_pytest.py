# ============================================================================
# 11 - Testing with pytest (درس: كيف تكتب اختبارات)
# ============================================================================
# الدرس الحادي عشر: الاختبار = شبكة أمان تعيد كتابة الكود بثقة.
# pytest هو المعيار: دوال تبدأ بـ test_ و asserts عادية — بدون boilerplate
# مثل unittest. ملف 12_tests_example.py فيه تطبيق كامل تمشيه بنفسك.
# ============================================================================

import subprocess
import sys


# ============================================================================
# Part 1: Anatomy of a test (شرح بالكود — هذه أمثلة تُشغَّل يدويًا هنا
#          و بـ pytest في ملف 12)
# ============================================================================
def add(a: int, b: int) -> int:
    return a + b


def divide(a: float, b: float) -> float:
    if b == 0:
        raise ZeroDivisionError("b must not be zero")
    return a / b


# --- شكل الاختبار: دالة عادية، اسمها test_، والـ assert وحدها هي الحكم ---
def test_add() -> None:
    """أبسط اختبار: happy path."""
    assert add(2, 3) == 5


def test_add_negative() -> None:
    assert add(-1, -1) == -2


def test_divide_raises() -> None:
    """اختبار الاستثناءات: مع pytest نكتب context manager خاص."""
    try:
        divide(1, 0)
        raised = False
    except ZeroDivisionError:
        raised = True
    assert raised, "divide(1, 0) should raise ZeroDivisionError"


def demo_manual_run() -> None:
    """نفس الاختبارات تُشغَّل يدويًا هنا (بدون pytest) لترى الفكرة."""
    print("=== Running tests manually (no pytest needed) ===")
    tests = [test_add, test_add_negative, test_divide_raises]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")


# ============================================================================
# Part 2: Rules of pytest (شرح نظري)
# ============================================================================
def explain_pytest_rules() -> None:
    print("""
=== pytest rules ===
1. File name:  test_*.py  أو  *_test.py
2. Function:   def test_something():      (بداية test_)
3. No class needed — لكن يُسمح: TestCalculator (بدون __init__)
4. الحكم = assert عادي. فشل الـ assert → pytest يعرض القيم الجانبية!
5. تشغيل:      pytest                 (من جذر المشروع)
               pytest 12_tests_example.py -v    (verbose)
               pytest -k "total"     (اختبارات بالاسم)

6. Fixtures = دوال تحضّر بيانات (تُمرَّر بالاسم):

       import pytest

       @pytest.fixture
       def cart():
           return ShoppingCart()        # كائن نظيف لكل اختبار

       def test_total(cart):            # pytest يحقن الـ fixture
           cart.add("pen", 5)
           assert cart.total() == 5

7. parametrize = نفس الاختبار ببيانات متعددة:

       @pytest.mark.parametrize("a, b, expected", [
           (2, 3, 5), (-1, 1, 0), (0, 0, 0),
       ])
       def test_add_params(a, b, expected):
           assert add(a, b) == expected

8. استثناءات:  import pytest → with pytest.raises(ZeroDivisionError)
""")


# ============================================================================
# Part 3: Run pytest on file 12 (إن وُجد)
# ============================================================================
def run_file12_if_available() -> None:
    print("=== pytest on 12_tests_example.py ===")
    cmd = [sys.executable, "-m", "pytest", "12_tests_example.py", "-v",
           "--no-header", "-q"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=60)
        tail = "\n".join(result.stdout.strip().splitlines()[-3:])
        print(tail if tail else "(no output)")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("pytest not installed → pip install pytest")


def main() -> None:
    print("######## 11 - TESTING WITH PYTEST ########\n")
    demo_manual_run()
    explain_pytest_rules()
    print()
    run_file12_if_available()
    print("\n✅ test_ + assert = pytest | fixtures inject | now open file 12!")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب 3 اختبارات لـ multiply(a, b) (اكتبها أنت): happy path،
#    صفر، وقيم سالبة. شغّلها بـ pytest.
#
# 2) أضف fixture باسم sample_cart يرجع ShoppingCart مملوءًا، ثم اكتب
#    اختبارين يستخدمانه معًا.
#
# 3) استخدم @pytest.mark.parametrize لاختبار add بـ 5 أزواج قيم
#    (منها (-5, 5) و (0, 0)).
#
# 4) اكتب اختبارًا يفشل عمدًا (assert 2 + 2 == 5) وشغّل pytest:
#    اقرأ الـ output — هل يظهر لك الطرفان؟ لماذا هذا مفيد؟
#
# 5) اكتب test يستعمل pytest.raises مع match="zero" للتحقق من رسالة
#    الاستثناء نفسه.
# ============================================================================

if __name__ == "__main__":
    main()
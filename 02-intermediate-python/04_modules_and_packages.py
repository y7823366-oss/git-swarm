# ============================================================================
# 04 - Modules & Packages (الحزم والـ import)
# ============================================================================
# الدرس الرابع: module = ملف .py واحد، package = مجلد فيه __init__.py.
# نتعلم هنا: كيف يبحث بايثون عن imports؟ ما معنى __name__ == "__main__"؟
# وكيف تنشئ package صغيرًا خاصًا بك مثل ما تفعل libraries الكبيرة.
# ============================================================================

import math
import random
import sys
from datetime import datetime, timedelta
from collections import Counter
from pathlib import Path


def demo_import_basics() -> None:
    print("=== Import mechanics ===")
    print(f"Module search path (sys.path)[:3]:")
    for p in sys.path[:3]:
        print(f"   {p!r}")
    # بايثون يبحث: 1) builtin  2) sys.path (cwd, ثم site-packages)

    print(f"math.__name__      → {math.__name__}")
    print(f"math is cached?    → sys.modules['math'] is math: "
          f"{sys.modules['math'] is math}")   # import مرة واحدة فقط!

    print(f"Current file name  → {__file__}")
    print(f"__name__ in THIS file → {__name__!r}")
    # عند التشغيل المباشر: __name__ == '__main__'
    # عند الاستيراد من ملف آخر: __name__ == '04_modules_and_packages'


def demo_name_main() -> None:
    print("\n=== __name__ == '__main__' ===")
    import this  # noqa — module Zen of Python (اختياري، لطيف)
    lines = this.s.splitlines()[:4]   # النص داخل السكربت نفسه!
    for line in lines:
        print("   ", line)
    print("   ... (20 lines total)")
    # لماذا نحتاجها؟ حتى الملف يخدم غرضين:
    #   python 04_...py  → يعمل كسكربت
    #   import 04_...    → يعرّض الدوال فقط بدون تشغيل main()


def demo_useful_stdlib() -> None:
    print("\n=== Useful stdlib modules ===")

    # math — حسابيات
    print(f"math.sqrt(144)  = {math.sqrt(144)}")
    print(f"math.pi         = {math.pi:.5f}")

    # random — عشوائية (مهمة في ML للتشبيث/seeding)
    random.seed(42)
    print(f"random.randint(1,10) seeded → {random.randint(1, 10)}")
    print(f"random.sample(range(20), 4) → {random.sample(range(20), 4)}")

    # datetime —时间与 التوقيتات (ستحتاجها في logging)
    now = datetime.now()
    print(f"now             → {now:%Y-%m-%d %H:%M:%S}")
    print(f"+ 90 days       → {now + timedelta(days=90):%Y-%m-%d}")

    # collections.Counter — عدّ العناصر (شائع في NLP!)
    words = "the cat the dog the cat".split()
    print(f"Counter(words)  → {Counter(words)}")
    print(f"most_common(1)  → {Counter(words).most_common(1)}")

    # pathlib — مسارات الملفات (الدرس القادم بالتفصيل)
    print(f"cwd via Path    → {Path.cwd().name}")


def explain_package_layout() -> None:
    """شرح نظري + عملي لإنشاء package صغير."""
    print("\n=== Creating a tiny package ===")
    print("""
Layout on disk (on your machine):

    mytools/
    ├── __init__.py        ← يحوّل المجلد إلى package
    ├── math_utils.py
    └── text_utils.py

    mytools/__init__.py:
        from .math_utils import average
        from .text_utils import slugify

    mytools/math_utils.py:
        def average(nums):
            return sum(nums) / len(nums)

    mytools/text_utils.py:
        def slugify(text):
            return text.lower().replace(" ", "-")

Then in your script (same folder):

    from mytools import average, slugify
    print(average([1, 2, 3]), slugify("Hello World"))

Relative imports (. و ..) تعمل داخل الـ package فقط.
الاستيراد المطلق (absolute) يعمل في الحالتين وهو الأفضل غالبًا.
""")

    # نسخة حية: ننشئ الـ package في مجلد مؤقت ونتأكد
    root = Path("demo_pkg_tmp")
    (root / "mytools").mkdir(parents=True, exist_ok=True)
    (root / "mytools" / "__init__.py").write_text(
        "from .math_utils import average\n")
    (root / "mytools" / "math_utils.py").write_text(
        "def average(nums):\n    return sum(nums) / len(nums)\n")

    sys.path.insert(0, str(root.resolve()))
    try:
        from mytools import average
        print(f"Live check → average([2,4,6]) = {average([2, 4, 6])}")
    finally:
        sys.path.pop(0)
        import mytools, mytools.math_utils
        del sys.modules["mytools"], sys.modules["mytools.math_utils"]
        import shutil
        shutil.rmtree(root)          # يمسح المجلد كاملاً مع __pycache__


def main() -> None:
    print("######## 04 - MODULES & PACKAGES ########\n")
    demo_import_basics()
    demo_name_main()
    demo_useful_stdlib()
    explain_package_layout()
    print("✅ Module = file | Package = folder | import caches in sys.modules")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب ملفين a.py و b.py: في a دالة greet()، وفي b استوردها واستدعها.
#    اطبع __name__ داخل a.py لتراه 'a' وليس '__main__'.
#
# 2) أنشئ package باسم mytools يحتوي text_utils.py فيه slugify().
#    ثم استورده وجرّبه على "Machine Learning Basics".
#
# 3) استخدم collections.Counter لحساب أحرف كلمة "mississippi" واطبع
#    أكثر 3 أحرف تكرارًا.
#
# 4) اطبع sys.path كاملاً ثم أضف مجلدًا إليه بـ sys.path.append وجرّب
#    import من ملف موجود فيه (ثم أعد الـ pop).
#
# 5) ما الفرق بين `import math` و `from math import *` و
#    `import math as m`؟ اكتب مثالًا لكل واحد ومتى تفضّل كلًّا منها.
# ============================================================================

if __name__ == "__main__":
    main()
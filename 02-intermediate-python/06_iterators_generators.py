# ============================================================================
# 06 - Iterators & Generators
# ============================================================================
# الدرس السادس: iterator = كائن يعيد next() حتى يرفع StopIteration.
# generator = دالة فيها yield تُنتج قيمًا "كسلًا" (lazy) عند الطلب فقط.
# هذه أهم أدوات بايثون للذاكرة: ملف 10GB؟ تتدفق سطرًا سطرًا بدون تحميله.
# ============================================================================

from itertools import chain, islice, groupby


# ============================================================================
# Part 1: Iterator protocol يدويًا
# ============================================================================
class CountUp:
    """Manual iterator: نكتب __iter__ و __next__ بأنفسنا."""

    def __init__(self, start: int, stop: int):
        self.current = start
        self.stop = stop

    def __iter__(self):
        return self                     # iterator من نفسه

    def __next__(self) -> int:
        if self.current >= self.stop:
            raise StopIteration         # نهاية التكرار
        self.current += 1
        return self.current - 1


def demo_iterators() -> None:
    print("=== Iterator protocol ===")
    it = CountUp(5, 9)
    print(f"next(it)      → {next(it)}")
    print(f"next(it)      → {next(it)}")

    # for loop = سكر نحو: iter() ثم next() حتى StopIteration
    print(f"list(it)      → {list(it)}")   # أكمل الباقي

    # كل iterable تقريبًا: list, dict, str, file...
    s = "py"
    itr = iter(s)
    print(f"iter('py')    → {next(itr)!r}, {next(itr)!r}")


# ============================================================================
# Part 2: Generators with yield
# ============================================================================
def countdown(n: int):
    """Generator: yield يجمّد الدالة عند كل قيمة وتكمل عند next()."""
    print(f"  countdown({n}) started")
    while n > 0:
        yield n
        n -= 1
    print(f"  countdown({n}) done")


def read_lines_lazy(path) -> None:
    """نمط file-as-generator: سطر واحد في الذاكرة فقط."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:                    # الملف نفسه iterator!
            yield line.strip().upper()


def demo_generators() -> None:
    print("\n=== Generators (yield) ===")
    gen = countdown(3)
    print(f"type → {type(gen).__name__}")
    print(f"next → {next(gen)}, next → {next(gen)}")
    print(f"rest → {list(gen)}")

    # generator function تُرجع generator — لا تُنفَّذ أي سطور بعد!
    big = (x * x for x in range(10**9))   # generator expression: بدون قوسين
    print(f"Lazy square of 10^9 items created; first 3:")
    print(f"  {list(islice(big, 3))}")     # نأخذ 3 فقط → فوري

    # استهلاك ذاكرة حقيقي: list vs generator
    import sys
    print(f"list: {sys.getsizeof([1]*100000)} bytes vs "
          f"gen: {sys.getsizeof(x for x in range(100000))} bytes")

    # ملف كـ generator
    p = "demo_lazy.txt"
    with open(p, "w", encoding="utf-8") as f:
        f.write("hello\nworld\nyield\n")
    print(f"Lazy file lines → {list(read_lines_lazy(p))}")
    import pathlib; pathlib.Path(p).unlink()


# ============================================================================
# Part 3: itertools — chain / islice / groupby
# ============================================================================
def demo_itertools() -> None:
    print("\n=== itertools ===")

    # chain: دمج iterators متتالية بدون قائمة وسطية
    a, b = [1, 2], (3, 4)
    print(f"chain      → {list(chain(a, b))}")
    print(f"chain.from_iterable → {list(chain.from_iterable([[1,2],[3]]))}")

    # islice: نافذة على أي iterator (مثل s[a:b] لكن كسول)
    print(f"islice     → {list(islice(countdown(100), 2, 5))}")

    # groupby: تجميع العناصر المتجاورة حسب مفتاح
    # ⚠️ يتطلب الترتب بالمفتاح أولًا!
    records = [("fruits", "apple"), ("fruits", "fig"), ("veg", "carrot")]
    records.sort(key=lambda r: r[0])
    for key, group in groupby(records, key=lambda r: r[0]):
        names = [item for _, item in group]
        print(f"groupby    → {key}: {names}")


def main() -> None:
    print("######## 06 - ITERATORS & GENERATORS ########\n")
    demo_iterators()
    demo_generators()
    demo_itertools()
    print("\n✅ Generators: lazy, memory-friendly, infinite-capable.")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب generator اسمه fib() يعيد متتالية فيبوتشي إلى ما لا نهاية،
#    ثم اطبع أول 10 بـ islice. (تلميح: while True + yield)
#
# 2) اكتب generator اسمه squares_of_evens(n) يمر على range(n) ويعيد
#    مربعEven فقط. قارن: generator expression مقابل list comprehension
#    في الذاكرة.
#
# 3) حوّل كلاس CountUp إلى generator function باسم count_up(start, stop)
#    وأثبت أن list(count_up(1,5)) == list(CountUp(1,5)).
#
# 4) استخدم chain مع 3 قوائم أرقام و sort them: هل sorting يفقد الـ laziness؟
#    اكتب comment يشرح.
#
# 5) اقرأ ملفًا كبيرًا (أنشئ واحدًا بـ 1000 سطر) عداد الكلمات سطرًا سطرًا
#    بـ generator — بدون read() واحد ضخم.
# ============================================================================

if __name__ == "__main__":
    main()
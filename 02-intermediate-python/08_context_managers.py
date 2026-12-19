# ============================================================================
# 08 - Context Managers (with / __enter__ / __exit__ / contextlib)
# ============================================================================
# الدرس الثامن: with هو "setup + teardown مضمون": حتى لو رفع الخطأ،
# يُغلق الملف/يتوقف المؤقت. الملفات استخدمناه، والآن نتعلم كيف نصنع
# context manager خاصًا بنا — كما في PyTorch مع torch.no_grad().
# ============================================================================

import time
from contextlib import contextmanager, suppress


# ============================================================================
# Part 1: The problem with-open solves (class-based CM)
# ============================================================================
class Timer:
    """Context manager يقيس زمن أي block."""

    def __enter__(self) -> "Timer":
        """يُستدعى عند دخول with —返回值 يخزن في as-变量."""
        self.start = time.perf_counter()
        print("  [Timer] entered")
        return self                        # هذا ما يصل إلى المتغير as t

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """يُستدعى عند الخروج — دائمًا (نجاح أو خطأ).
        exc_type=None لو لم يرفع block أي استثناء."""
        self.elapsed = time.perf_counter() - self.start
        status = "error" if exc_type else "ok"
        print(f"  [Timer] exit ({status}) elapsed={self.elapsed:.4f}s")
        return False   # True = "ابتلع الاستثناء"! False = أعد رفعه


class ManagedFile:
    """إعادة كتابة with open يدويًا لفهم آلية enter/exit."""

    def __init__(self, path: str, mode: str = "r"):
        self.path, self.mode = path, mode

    def __enter__(self):
        self.file = open(self.path, self.mode, encoding="utf-8")
        return self.file                    # مع f = ManagedFile(...) as f

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()                   # finally مضمون


def demo_class_cms() -> None:
    print("=== Class-based context managers ===")
    with Timer() as t:
        total = sum(range(1_000_000))
        print(f"  sum = {total}")

    with Timer():                           # بدون as — مسموح
        time.sleep(0.02)

    try:
        with Timer():
            raise ValueError("boom inside with!")
    except ValueError:
        print("  __exit__ returned False → error re-raised ✔")

    # ManagedFile بدل with open
    path = "demo_cm.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("via ManagedFile\n")
    with ManagedFile(path) as f:
        print(f"  read → {f.read().strip()!r}")
    import pathlib; pathlib.Path(path).unlink()


# ============================================================================
# Part 2: @contextmanager — decorator بدل الكلاس
# ============================================================================
@contextmanager
def open_and_count(path: str, mode: str = "w+"):
    """setup قبل yield، teardown بعده. yield يمرر الكائن للـ with-as var."""
    f = open(path, mode, encoding="utf-8")
    try:
        print("  [open_and_count] opened")
        yield f                              # ← كل ما قبل yield = __enter__
    finally:
        f.seek(0)
        lines = len(f.readlines())           # كل ما بعد yield = __exit__
        f.close()
        print(f"  [open_and_count] closed, {lines} lines written")


@contextmanager
def quiet():
    """Context manager بلا قيمة — yield فقط (بدون as)."""
    yield


def demo_contextlib() -> None:
    print("\n=== contextlib ===")
    with open_and_count("demo_counter.txt") as f:
        f.write("line 1\nline 2\n")

    with quiet():
        pass                                  # yield فارغ = مسموح

    # suppress: تجاهل استثناءات محددة (بديل try/except: pass)
    print("\n=== contextlib.suppress ===")
    with suppress(FileNotFoundError):
        open("does_not_exist.txt").read()
        print("  (never reached)")
    print("  FileNotFoundError swallowed ✔")

    # suppress مع الاستيراد: نمط شائع جدًا
    with suppress(ImportError):
        import ujson                          # مكتبة خارجية غير مثبتة
    print("  missing import handled ✔")


def main() -> None:
    print("######## 08 - CONTEXT MANAGERS ########\n")
    demo_class_cms()
    demo_contextlib()
    print("\n✅ with = guaranteed __exit__ | @contextmanager = 5-line CMs")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب context manager باسم chdir(path) يدخل مجلدًا ويخرج منه بعد
#    الانتهاء (استخدم os.chdir و حفظ المجلد الأصلي).
#
# 2) عدّل Timer بحيث يطبع النتيجة حتى لو فشل الـ block (استخدم exc_val
#    في __exit__ لطباعة نوع الاستثناء).
#
# 3) عدّل __exit__ في Timer ليعيد True (ابتلاع الاستثناء) وجرّب نفس
#    block الذي يرفع ValueError — أين ذهب الخطأ؟
#
# 4) اكتب @contextmanager باسم paused(seconds) يطبع "resuming..." قبل
#    yield و "paused" بعده (استخدم time.sleep بعد الـ yield).
#
# 5) اكتب ManagedFile يدعم mode="w" مع counter: بعد الخروج احسب عدد
#    الأحرف المكتوبة (فكر: ماذا تعرف قبل الـ yield وبعده؟).
# ============================================================================

if __name__ == "__main__":
    main()
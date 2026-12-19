# ─────────────────────────────────────────────────────────────
# 11_error_handling.py — معالجة الأخطاء والاستثناءات
# ─────────────────────────────────────────────────────────────
# try/except/else/finally بالتفصيل، رفع الأخطاء برaise، بناء
# استثناء مخصص، والفرق بين فلسفتي EAFP و LBYL.
# ─────────────────────────────────────────────────────────────
"""
Error Handling — exceptions are normal control flow in Python.

Errors are RAISED, propagation UP the call stack, caught by `except`.
Order: try -> (except) -> else (no error) -> finally (ALWAYS runs).

Philosophy:
  LBYL (look before you leap): check first  -> if k in d: ...
  EAFP (easier to ask forgiveness): try it, catch it -> Python's favorite
"""


def try_except_basics() -> None:
    """Catching specific exception types."""
    data = {"a": "1", "b": "2"}

    def convert(s: str) -> int:
        return int(s)

    for value in ["42", "abc"]:
        try:
            result = convert(value)
        except ValueError:            # WRONG TYPE of string
            print(f"  {value!r}: not a number!")
            result = 0
        print(f"  {value!r} -> {result}")

    # Exception object carries info:
    try:
        data["missing"]
    except KeyError as e:
        print("KeyError args:", e.args, "->", e)


def full_anatomy() -> None:
    """try / except / else / finally — know when each runs."""

    def divide(a, b):
        try:
            r = a / b
        except ZeroDivisionError as e:
            print("  except: caught ->", e)
            return None
        else:
            # runs ONLY if no exception was raised:
            print("  else: success path")
            return r
        finally:
            # runs ALWAYS — cleanup (close files, release locks):
            print("  finally: cleanup")

    print("divide(10, 2):"); divide(10, 2)
    print("divide(10, 0):"); divide(10, 0)


def catching_patterns() -> None:
    """Tuple of types, bare except, and exception hierarchy."""

    def risky(x):
        return 10 / x

    for x in [2, 0, "a"]:
        try:
            print(f"  10 / {x!r} =", risky(x))
        except (TypeError, ZeroDivisionError) as e:
            # one handler for multiple types:
            print("  caught:", type(e).__name__)

    # Hierarchy: catch the BASE class to catch all children:
    # Exception -> ValueError/TypeError/KeyError/... -> BaseException
    try:
        int("x")
    except Exception as e:      # catches ValueError (a subclass)
        print("  is ValueError?", isinstance(e, ValueError))

    # ⚠ Bare `except:` also catches KeyboardInterrupt/SystemExit —
    #   prefer `except Exception:` when in doubt.


def raising_and_custom() -> None:
    """raise — signal errors; custom classes name YOUR domain errors."""

    class GradeBookError(Exception):
        """Base class for all our project's errors."""

    class UnknownStudentError(GradeBookError):
        def __init__(self, name: str):
            super().__init__(f"no student named {name!r}")
            self.name = name            # structured info on the error

    def add_grade(name: str, grade: float) -> None:
        if grade < 0 or grade > 100:
            raise ValueError(f"grade must be 0..100, got {grade}")
        if name not in {"sara", "ali"}:
            raise UnknownStudentError(name)

    for name, grade in [("sara", 95), ("sara", 150), ("ghost", 90)]:
        try:
            add_grade(name, grade)
            print(f"  {name}: ok")
        except UnknownStudentError as e:
            print(f"  {name}: unknown student {e.name!r} ({e})")
        except ValueError as e:
            print(f"  {name}: {e}")
        # more specific FIRST, base class LAST!


def eafp_vs_lbyl() -> None:
    """Two philosophies — Python prefers EAFP."""
    config = {"lr": 0.01}

    # LBYL — look before you leap (check, then use):
    if "batch" in config:
        print("  batch:", config["batch"])
    print("  LBYL done")

    # EAFP — ask forgiveness (use, catch if missing):
    try:
        print("  batch:", config["batch"])
    except KeyError:
        print("  batch: not set (EAFP)")

    # EAFP wins when failure is uncommon (less work on happy path);
    # LBYL wins when you must check WITHOUT side effects.
    # dict.get() is LBYL sugar; try/except d[key] is EAFP sugar.


def main() -> None:
    print("--- try/except basics ---");  try_except_basics()
    print("\n--- full anatomy ---");     full_anatomy()
    print("\n--- catching patterns ---"); catching_patterns()
    print("\n--- raise & custom ---");    raising_and_custom()
    print("\n--- EAFP vs LBYL ---");      eafp_vs_lbyl()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Write parse_int(s) that returns int(s) or -1 on ANY error —
#    catch Exception and print its type.
# 2) Trace it on paper: try/except/else/finally with a `return`
#    inside each block — which prints run? Then verify with
#    divide(10, 0) and divide(10, 2).
# 3) Define NegativeGradeError(GradeBookError) that stores the bad
#    grade, and rewire add_grade to raise it instead of ValueError.
# 4) Write safe_get(d, path) for nested dicts like {"a": {"b": 1}}
#    with path="a.b.c" using EAFP (split on "." and dive in).
# 5) Find out WHEN finally runs even on return: make a function
#    with finally: print("bye") and return inside try — observe,
#    then make finally modify the return value and see what happens.
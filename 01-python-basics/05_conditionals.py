# ─────────────────────────────────────────────────────────────
# 05_conditionals.py — الشروط واتخاذ القرار
# ─────────────────────────────────────────────────────────────
# عمليات المقارنة والمنطق، if/elif/else وتداخلها، قيمة Truthiness
# لأي كائن، وصيغة match-case الحديثة (Python 3.10+).
# ─────────────────────────────────────────────────────────────
"""
Conditionals — making your program decide things.

if/elif/else run the FIRST true branch only. Comparison:
== != < > <= >=   (== for equality, NOT `=` which assigns!)
Logical: and / or / not — they SHORT-CIRCUIT (stop at the answer).
"""


def comparisons() -> None:
    """Comparisons always produce a bool."""
    print(3 == 3.0, "3" == 3)          # True, False (type matters)
    print(3 < 4 <= 5)                  # CHAINED comparisons! (unique)
    print(not (3 > 4), 3 != 4)
    # `in` is also a test:
    print("py" in "python", 3 in [1, 2, 3])


def if_elif_else() -> None:
    """Grade classifier — the classic first branching program."""

    def grade(score: int) -> str:
        if score >= 90:
            return "A"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        else:
            return "F"                  # no score passed -> F

    for s in [95, 82, 77, 61, 40]:
        print(f"{s:>3} -> {grade(s)}")

    # Ternary expression: value_a if condition else value_b
    n = 7
    print(n, "is", "odd" if n % 2 else "even")


def truthiness() -> None:
    """Every object is truthy or falsy — no need for `x is not None`.

    FALSY:  False, None, 0, 0.0, "", [], (), {}, set()  (all "empty")
    EVERYTHING ELSE is truthy.
    """
    for value in [0, 1, "", "hi", [], [0], None, {}, {"a": 1}]:
        print(f"{value!r:>10} -> {bool(value)}")

    # Idiomatic uses:
    items = []
    if items:                       # instead of len(items) > 0
        print("has items")
    else:
        print("empty list — truthiness at work")

    name = ""
    print(name or "anonymous")     # `or` returns first TRUTHY value!


def logical_operators() -> None:
    """and/or return an OPERAND, not necessarily a bool."""
    print(True and "yes")          # 'yes'  (last truthy wins)
    print(False and "yes")         # False  (short-circuit at 1st)
    print("" or "default")         # 'default'
    print(0 or None or "fallback")

    # Short-circuit = the right side may never be evaluated:
    def expensive() -> str:
        print("  (expensive() ran)")
        return "value"

    x = None
    print(x is not None and expensive())   # expensive() SKIPPED
    print(x is not None or expensive())    # ran this time


def match_case() -> None:
    """match/case (3.10+): structured switch — matches PATTERNS."""
    command = "rename"

    match command:
        case "open":
            result = "opening file"
        case "rename":
            result = "renaming file"      # simple value pattern
        case "delete" | "remove":         # OR pattern
            result = "deleting"
        case _:
            result = "unknown command"    # `_` wildcard (like else)
    print("command:", command, "->", result)

    # Pattern matching goes further — unpack shapes:
    match [1, 2, 3]:
        case [x, y, z]:
            print(f"three items: {x}, {y}, {z}")
        case [only]:
            print("one item")
        case []:
            print("empty")


def main() -> None:
    print("--- comparisons ---");   comparisons()
    print("\n--- if/elif/else ---"); if_elif_else()
    print("\n--- truthiness ---");   truthiness()
    print("\n--- logical operators ---"); logical_operators()
    print("\n--- match-case ---");   match_case()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Write leap_year(year) -> bool: divisible by 4 AND (not 100
#    OR 400). Test 2024, 1900, 2000.
# 2) Predict before running: print(1 or 5), print(3 and 5),
#    print([] or "hi"). Verify each.
# 3) Rewrite your grade() function from if/elif into a single
#    match-case using case s if s >= 90 style guards (case _ if ...).
# 4) Write fizzbuzz(n): print 1..n with "Fizz" (÷3), "Buzz" (÷5),
#    "FizzBuzz" (÷15) using one if/elif/else chain.
# 5) Write describe(value) that prints the type AND truthiness of
#    any value passed in, using isinstance() and bool().
# ─────────────────────────────────────────────────────────────
# 03_strings.py — النصوص: فهرسة، تقطيع، دوال، وf-strings
# ─────────────────────────────────────────────────────────────
# أهم ملف بعد المتغيرات! تتعلم indexing و slicing على النصوص،
# الدوال الأساسية split/join/strip/replace/find، وf-strings بكل
# تنسيقاتها، مع حيلة شائعة لكل عملية (strings غير قابلة للتعديل).
# ─────────────────────────────────────────────────────────────
"""
Strings — Python's most-used type.

Strings are IMMUTABLE sequences of characters: every "modification"
(slicing, replace, ...) returns a NEW string; the original never changes.
Indexing starts at 0, negative indexes count from the end, and
slices are [start:stop:step] with stop EXCLUDED (like ranges).
"""

TEXT = "Python for LLMs"


def indexing() -> None:
    """p y t h o n ...  — index 0..n-1, or -1..-n for the last chars."""
    s = "Python"
    print(s[0], s[1], s[6 - 1])       # P y n
    print(s[-1], s[-3])               # n o  (last char, third from end)
    # len() is O(1) for strings:
    print("length:", len(s))


def slicing() -> None:
    """s[start:stop:step] — stop excluded, defaults are smart."""
    s = TEXT
    print(s[0:6])        # 'Python'  (start 0 optional)
    print(s[7:])         # 'for LLMs' (to the end)
    print(s[:6])         # 'Python'  (from the start)
    print(s[::2])        # every 2nd char  -> step 2
    print(s[::-1])       # REVERSE a string — the classic trick!

    # Slicing never raises on out-of-range (unlike indexing!):
    print(s[100:])       # '' empty string, no error


def methods_demo() -> None:
    """The everyday string methods (all return NEW strings)."""
    s = "  Python, Data, AI  "

    print(repr(s.strip()))          # cut whitespace both ends
    parts = s.strip().split(", ")   # split -> list of substrings
    print(parts)                    # ['Python', 'Data', 'AI']
    print("-".join(parts))          # join a list back into a string

    print("Python for LLMs".replace("LLMs", "AI"))
    print(TEXT.find("for"), TEXT.find("Java"))   # 7 / -1 (not found!)
    print(TEXT.count("o"))          # 2

    # case:
    print(TEXT.upper(), "|", TEXT.lower(), "|", TEXT.title())

    # startswith/endswith — used in validation constantly:
    print(TEXT.startswith("Python"), TEXT.endswith("LLMs"))


def f_strings() -> None:
    """f-strings: THE way to format. Prefix f, embed {expressions}."""
    name, score, pi = "Sara", 94.5678, 3.14159

    print(f"{name} scored {score}")

    # Format spec after ':'  ->  [[fill]align][width][.precision]
    print(f"{score:.2f}")          # 94.57  (2 decimals)
    print(f"{score:>10.1f}|")      # right-aligned in width 10
    print(f"{name:*^14}")          # centered with '*' fill
    print(f"{pi:.4e}")             # scientific notation
    print(f"{1_000_000:,}")        # 1,000,000  (thousands separator)
    print(f"{0.75:.0%}")           # 75%
    print(f"hex={255:x}  bin={5:b}")


def string_tricks() -> None:
    """Handy real-world patterns you'll reuse forever."""
    csv = "sara,95;ali,88;noor,72"

    # parse a fake CSV:
    for row in csv.split(";"):
        name, _, grade = row.partition(",")   # partition -> 3-tuple
        print(f"{name:>6} -> {grade}")

    # immutability check: methods return new strings
    s = "hello"
    t = s.upper()
    print(s, t, "same object?", s is t)   # False -> new object

    # in / not in — substring test (truthiness of "" is False)
    print("for" in TEXT, "java" in TEXT)

    # multi-line text via triple quotes (also for prompts/reports)
    report = f"""
=== Report ===
  {TEXT}
  length: {len(TEXT)}
"""
    print(report)

    # ord/chr: char <-> code point
    print(chr(127775), ord("A"))   # 🐯 A


def main() -> None:
    print("--- indexing ---");        indexing()
    print("\n--- slicing ---");        slicing()
    print("\n--- methods ---");        methods_demo()
    print("\n--- f-strings ---");      f_strings()
    print("\n--- tricks ---");         string_tricks()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Given s = "programming", print 'prog' and 'ming' with slices,
#    then reverse it with [::-1].
# 2) Count vowels in "Artificial Intelligence" using a loop + `in`.
# 3) "a,b,,c" .split(",") -> ['a', 'b', '', 'c']. Write code that
#    splits and drops empty items using a comprehension (file 10).
# 4) Center a string in a 20-char box: print(f"{word:^20}") and
#    verify with len() that every line is exactly 20 chars.
# 5) Take "one two three" and build "three two one" using only
#    split/join/reverse (no loops) — hint: reversed(list) + join.
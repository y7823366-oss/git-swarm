# ─────────────────────────────────────────────────────────────
# 08_dicts_sets_tuples.py — الحاويات الأربع الأساسية
# ─────────────────────────────────────────────────────────────
# القاموس dict للعلاقات مفتاح/قيمة والمجموعة set لإزالة التكرار
# والعمليات على المجموعات، والـ tuple للعناصر الثابتة وفك الحزم،
# ومتى تستخدم كل واحدة من الأربعة.
# ─────────────────────────────────────────────────────────────
"""
dict / set / tuple — the other three containers.

list  : ordered, mutable, allows duplicates
tuple : ordered, IMMUTABLE, allows duplicates  -> fast, hashable keys
dict  : key -> value lookup (insertion-ordered since 3.7)
set   : unordered, unique items, fast membership + math ops

Rule of thumb:
  ordered sequence?      -> list (or tuple if fixed)
  lookup by name?        -> dict
  uniqueness / overlap?  -> set
"""


def dicts_demo() -> None:
    """dict — key:value pairs, O(1) lookup by key."""
    student = {"name": "Sara", "age": 22, "gpa": 3.8}

    print(student["name"])               # read (KeyError if missing!)
    student["gpa"] = 3.9                 # update
    student["city"] = "Riyadh"           # insert new key
    print(student)

    print("--- safe access ---")
    print(student.get("phone"))          # None if missing (no crash)
    print(student.get("phone", "n/a"))   # custom default
    print("city" in student)             # key membership (not value!)

    print("--- iteration ---")
    for key in student:                  # keys by default
        print(f"  {key} = {student[key]}")
    for k, v in student.items():         # both at once (idiomatic)
        print(f"  {k:>5}: {v}")
    print(list(student.keys())[:2], list(student.values())[:2])


def sets_demo() -> None:
    """set — unique items + fast math. Built from any iterable."""
    grades_a = {90, 85, 95, 85}          # literal (dup dropped!)
    grades_b = set([95, 97, 85])
    print("a =", grades_a, "(85 deduped)")

    print("union     |:", grades_a | grades_b)   # all items
    print("intersection &:", grades_a & grades_b) # in BOTH
    print("difference -:", grades_a - grades_b)  # in a not b
    print("symmetric ^:", grades_a ^ grades_b)   # in exactly one

    print("--- membership is O(1) vs O(n) for lists ---")
    print(85 in grades_a, 85 in [90, 85, 95, 85])

    # setdefault & common idsiom: count with sets/dicts
    words = "the quick the lazy the fox".split()
    print("unique words:", set(words))


def tuples_demo() -> None:
    """tuple — immutable sequence. Unpacking is the killer feature."""
    point = (3, 4)
    x, y = point                 # UNPACKING (works for any sequence)
    print("point:", point, "-> x =", x, ", y =", y)

    first, *rest = [1, 2, 3, 4]  # star-unpack: rest is a list
    print("first:", first, "rest:", rest)

    # Swapping — the famous one-tuple trick (no temp variable):
    a, b = 10, 20
    a, b = b, a
    print("swapped:", a, b)

    # Hashability: tuples (if items are hashable) can be dict keys
    coords = {}
    coords[(0, 0)] = "origin"
    print(coords)

    # Single-element tuple needs the comma: (5,)  — not (5)
    print("type (5):", type((5)).__name__, "| type (5,):", type((5,)).__name__)


def when_to_use_which() -> None:
    """A quick decision table, with code for each choice."""
    # ordered, may change          -> list
    tasks = ["buy milk", "study"]
    tasks.append("sleep")

    # fixed record (like a struct) -> tuple / NamedTuple
    rgb = (255, 128, 0)

    # config / index by name       -> dict
    config = {"lr": 0.001, "batch": 32}   # a training config you'll see!

    # de-dup / "have I seen it?"   -> set
    seen = set()
    for t in tasks:
        seen.add(t)
    print("seen set:", seen)

    # mutability matrix:
    print(f"{'type':<7}{'ordered':<9}{'mutable':<9}{'example'}")
    print(f"{'list':<7}{'yes':<9}{'yes':<9}[1, 2]")
    print(f"{'tuple':<7}{'yes':<9}{'no':<9}(1, 2)")
    print(f"{'dict':<7}{'yes':<9}{'yes':<9}{{'a': 1}}")
    print(f"{'set':<7}{'no':<9}{'yes':<9}{{1, 2}}")


def main() -> None:
    print("--- dict ---");    dicts_demo()
    print("\n--- set ---");    sets_demo()
    print("\n--- tuple ---");  tuples_demo()
    print("\n--- when to use which ---"); when_to_use_which()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Count letter frequencies in "mississippi" using a dict
#    (hint: counts[ch] = counts.get(ch, 0) + 1).
# 2) Given two class lists, find students in BOTH classes (set op),
#    then in exactly one class.
# 3) Group words by first letter into a dict of lists:
#    {"m": ["man", "moon"], ...} for a sample word list.
# 4) Swap a, b using tuple unpacking, then do it again with a, b
#    = b, a and explain why no temp variable is needed.
# 5) Why can a tuple be a dict key but a list cannot? Build a dict
#    keyed by (row, col) tuples, then try with a list and read the
#    TypeError message.
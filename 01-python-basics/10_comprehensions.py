# ─────────────────────────────────────────────────────────────
# 10_comprehensions.py — التعبير: بناء المجموعات بسطر واحد
# ─────────────────────────────────────────────────────────────
# List/dict/set comprehensions وصيغها، والتعبير المتداخل مثل
# تسطيح المصفوفات، و when clause للفلترة، مع متى تكون مفيدة
# ومتى تفرط فيها.
# ─────────────────────────────────────────────────────────────
"""
Comprehensions — build collections from iterables, declaratively.

Shape:  [expression  for item in iterable  if condition]
        {k: v for ...}   dict
        {expr for ...}   set
Read right-to-left: "give me `expression` for each `item` that passes `if`".
"""


def list_comprehensions() -> None:
    """[expr for x in iterable] — replaces map/filter loops."""
    # Classic loop equivalent:
    squares = []
    for n in range(6):
        squares.append(n * n)

    squares = [n * n for n in range(6)]          # same result
    print(squares)

    # With a filter (when clause) — like map + filter combined:
    evens = [n for n in range(20) if n % 2 == 0]
    print(evens)

    # Transform strings (you'll parse tokens/data like this in NLP):
    words = ["  Hello ", " WORLD ", "python"]
    cleaned = [w.strip().lower() for w in words]
    print(cleaned)

    # Expression can be a function of TWO iterables via zip:
    xs, ys = [1, 2, 3], [10, 20, 30]
    print([x + y for x, y in zip(xs, ys)])


def nested_comprehensions() -> None:
    """Nested for = read left-to-right as outer..inner loops.

    Order: for clause order MATCHES loop nesting order
    (unlike filter, which stays closest to its iterable).
    """
    matrix = [[1, 2], [3, 4], [5, 6]]

    # Flatten (2 levels):
    flat = [x for row in matrix for x in row]
    print("flat:", flat)

    # Transpose rows<->cols:
    transposed = [[row[i] for row in matrix] for i in range(2)]
    print("transposed:", transposed)

    # All pairs (Cartesian product):
    pairs = [(a, b) for a in "ab" for b in (1, 2)]
    print(pairs)


def dict_comprehensions() -> None:
    """{key_expr: value_expr for ...} — maps are comprehensible too."""
    names = ["sara", "ali", "noor"]
    lengths = {name: len(name) for name in names}
    print(lengths)

    # Filter + transform in one:
    scores = {"sara": 95, "ali": 0, "noor": 88, "zed": 71}
    passed = {n: s for n, s in scores.items() if s >= 60}
    print("passed:", passed)

    # Invert a dict (keys <-> values):
    inv = {s: n for n, s in scores.items()}
    print("inverted:", inv)


def set_comprehensions() -> None:
    """{expr for ...} — dedupes automatically."""
    words = ["apple", "Avocado", "banana", "apricot"]
    initials = {w[0].lower() for w in words}
    print("initials:", initials)          # {'a', 'b'} — dupes gone

    # Common real use: unique items across lists
    a, b = [1, 2, 3, 3], [3, 4, 4, 5]
    print("in a or b:", {x for x in a + b})


def generator_expression_preview() -> None:
    """Same syntax, PARENTHESES -> lazy generator (no list in memory!).

    Great when you iterate once (sum/max/any) on big data.
    """
    big = (n * n for n in range(1, 1_000_001))   # nothing computed yet
    print("type:", type(big).__name__)
    print("sum of squares:", sum(n * n for n in range(1, 101)))  # no parens needed as sole arg
    print("max even:", max(n for n in range(50) if n % 2 == 0))


def when_not_to_use() -> None:
    """Comprehension hygiene: if you need >1 `if` or 2 `for`,
    a normal loop is more readable. Readability > cleverness."""

    # ✗ too clever:
    x = [n for n in range(20) if n % 2 == 0 if n % 3 != 0 if n > 5]

    # ✓ fine (single condition):
    y = [n for n in range(20) if n % 2 == 0 and n % 3 != 0 and n > 5]
    print(x == y)

    # Rule of thumb: one line, one loop, one condition -> comprehension.
    # More -> plain for loop with a comment.


def main() -> None:
    print("--- list comprehensions ---"); list_comprehensions()
    print("\n--- nested ---");             nested_comprehensions()
    print("\n--- dict ---");               dict_comprehensions()
    print("\n--- set ---");                set_comprehensions()
    print("\n--- generator preview ---"); generator_expression_preview()
    print("\n--- when NOT to use ---");   when_not_to_use()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Build a list of all (x, y) with x in [1,2,3], y in [4,5] where
#    x + y is even — one comprehension, one when clause.
# 2) Convert "hello world python" into {first letter: [words]} —
#    start with a dict comprehension + setdefault, or a plain loop.
# 3) Flatten [[1,[2,3]], [4, [5]]] ONE level only (inner lists may
#    remain): [x for row in ... for x in row] should already do it —
#    verify and explain why depth-1 works.
# 4) Remove duplicates from [3,1,3,2,1] preserving ORDER —
#    hint: seen=set() + loop, or dict.fromkeys().
# 5) Time it: build 1..10_000_000 squares as list vs generator,
#    take sum() of each, compare memory with sys.getsizeof preview
#    and explain the difference.
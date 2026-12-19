# ─────────────────────────────────────────────────────────────
# 07_lists.py — القوائم: أهم بناء بيانات في بايثون
# ─────────────────────────────────────────────────────────────
# إنشاء القوائم وفهرستها وتقطيعها، دوال append/insert/pop/remove/sort
# و reverse، الفرق بين النسخ والمرجع (copy vs reference)، والقوائم
# المتداخلة مثل المصفوفات ثنائية الأبعاد.
# ─────────────────────────────────────────────────────────────
"""
Lists — mutable, ordered sequences.

vs strings (immutable): a list can grow, shrink, reorder IN PLACE.
Same indexing/slicing rules as strings, but a[:] gives a shallow copy.
⚠ The #1 beginner bug: assignment `b = a` does NOT copy — it aliases!
"""

GRID = [[1, 2, 3], [4, 5, 6]]  # nested list = matrix (preview of 2D)


def creating() -> None:
    """Several ways to build lists."""
    empty = []
    nums = [10, 20, 30]
    mixed = [1, "two", 3.0, True]          # lists hold ANY objects
    rng = list(range(5))                   # 0..4
    from_str = "a,b,c".split(",")          # ['a','b','c']
    zeros = [0] * 5                        # repeat trick
    print(nums, mixed, rng, from_str, zeros, sep="\n")


def index_and_slice() -> None:
    """Same rules as strings — but slices return lists you can assign!"""
    langs = ["py", "js", "go", "rust", "c"]
    print(langs[0], langs[-1], langs[1:3])

    langs[1] = "python"                    # mutable item!
    print(langs)
    langs[1:3] = ["python3", "golang"]     # slice assignment (any length)
    print(langs)
    print("len:", len(langs), "| 'go' in langs:", "go" in langs)


def methods_tour() -> None:
    """The everyday list methods."""
    scores = [88, 72, 95, 61, 95]

    scores.append(70)                      # add at END (most common)
    scores.insert(1, 80)                   # add at INDEX 1 (shifting)
    print(scores)

    last = scores.pop()                    # remove+return LAST
    idx = scores.pop(0)                    # remove+return at index 0
    scores.remove(80)                      # remove FIRST value 80 (by value)
    print("popped:", last, idx, "| now:", scores)

    scores.sort()                          # in-place sort!
    scores.sort(reverse=True)
    print("sorted desc:", scores)
    print("sorted() copy (no mutation):", sorted([3, 1, 2]))
    print("count(95):", scores.count(95), "| index(72):", scores.index(72))
    scores.reverse()                       # in-place reverse


def copy_vs_reference() -> None:
    """⚠ THE most important section in this file.

    b = a        -> ALIAS: same object, two names
    b = a[:]     -> SHALLOW COPY: new list, same inner objects
    copy.deepcopy / list(map(...)) for nested structures
    """
    a = [1, 2, 3]
    alias = a
    shallow = a[:]

    alias.append(99)
    shallow.append(42)
    print("a      =", a)        # [1, 2, 3, 99]  <- alias changed it!
    print("shallow=", shallow)

    # Nested lists: shallow copy shares the INNER lists!
    matrix = [[1, 2], [3, 4]]
    bad_copy = matrix[:]
    good_copy = [row[:] for row in matrix]   # row-by-row copy
    matrix[0][0] = 999
    print("matrix  =", matrix)
    print("bad copy=", bad_copy)      # inner row shared -> changed!
    print("good    =", good_copy)


def nested_lists() -> None:
    """2D lists = tables: grid[row][col]."""
    print("GRID:")
    for row in GRID:
        print(" ", row)
    print("element (1,2):", GRID[1][2])
    print("column 0 of all rows:", [row[0] for row in GRID])

    # Flattening:
    flat = [x for row in GRID for x in row]
    print("flat:", flat)

    # Unpacking rows (pairs with file 08):
    for r, c in zip([0, 1], GRID):
        print(f"row {r}: {c}")


def main() -> None:
    print("--- creating ---");        creating()
    print("\n--- index & slice ---"); index_and_slice()
    print("\n--- methods tour ---");  methods_tour()
    print("\n--- copy vs reference ---"); copy_vs_reference()
    print("\n--- nested lists ---");  nested_lists()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Build [1..10] with range, then: remove 5, add 11 at the front,
#    sort descending — all with methods, one line each.
# 2) Find the second-largest number in [4, 9, 1, 9, 7] WITHOUT
#    sort() — loop with max/ remove logic or track two variables.
# 3) Demonstrate the aliasing bug: a list of 3 lists, alias it,
#    mutate an inner list through the alias, show `a` changed.
#    Then fix with a proper 2-level copy.
# 4) Rotate a list one step right: [1,2,3,4] -> [4,1,2,3] using
#    slicing only (hint: lst[-1:] + lst[:-1]).
# 5) Transpose a 3x3 matrix (rows<->cols) with a comprehension.
# ─────────────────────────────────────────────────────────────
# 02_variables_and_types.py — المتغيرات والأنواع الأساسية
# ─────────────────────────────────────────────────────────────
# هنا تتعلم أن المتغير في بايثون "اسم يشير إلى كائن" وليس صندوقًا.
# الأنواع الأساسية: int, float, str, bool, NoneType + دالة type()
# والتحويل بين الأنواع (casting) مثل int() و str().
# ─────────────────────────────────────────────────────────────
"""
Variables & Types — everything in Python is an object.

A variable is a NAME bound to an object in memory:
    name = "Sara"   # the name `name` now points to a str object
No type declarations needed — the OBJECT has the type, not the name.
(Rebinding the name to another object is allowed even of another type.)
"""


def basics() -> None:
    age = 25            # int   — arbitrary precision integers
    height = 1.72       # float — 64-bit double (real numbers)
    name = "Sara"       # str   — text (unicode)
    is_student = True   # bool  — True/False (capitalized!)
    notes = None        # NoneType — "nothing" yet (null)

    print(f"age        = {age!r}   type: {type(age).__name__}")
    print(f"height     = {height!r}   type: {type(height).__name__}")
    print(f"name       = {name!r}   type: {type(name).__name__}")
    print(f"is_student = {is_student!r}   type: {type(is_student).__name__}")
    print(f"notes      = {notes!r}   type: {type(notes).__name__}")


def variables_are_names() -> None:
    """Key idea: assignment REBINDS a name, objects keep their type."""
    x = 10
    print("x =", x, "| type:", type(x).__name__)
    x = "now a string"          # same name, different object
    print("x =", x, "| type:", type(x).__name__)

    # Aliasing: two names, ONE object
    a = [1, 2, 3]               # list (preview of file 07)
    b = a                       # b points to the SAME list
    b.append(4)
    print("a =", a, " b =", b, " a is b:", a is b)  # -> [1, 2, 3, 4]

    # `is` compares identity (same object); `==` compares value.
    print("a == b:", a == b)


def type_tools() -> None:
    """type() gives the type; repr-style printing shows quotes."""
    print(type(42), sep="\n")
    print(isinstance(42, int))          # bool: is it an int?
    print(isinstance(42, (int, float))) # tuple of types: int OR float


def casting() -> None:
    """int() / float() / str() / bool() convert between types."""
    print("--- string -> number ---")
    print(int("42"), int(" 42 "))        # مسافات زائدة = مشكلة؟ لا!
    print(int(float("3.9")))             # correct: str -> float -> int

    print("--- number -> string ---")
    print("score: " + str(95))

    print("--- float -> int truncates (does NOT round!) ---")
    print(int(3.99), int(-3.99))         # -> 3 -3 (toward zero)
    print(round(3.99))                   # round is what you want: -> 4

    print("--- bool casting (truthiness preview) ---")
    print(bool(0), bool(1), bool(""), bool("hello"), bool(None))


def naming_rules() -> None:
    """Rules & conventions:
    - letters, digits, underscore; can't start with a digit
    - case-sensitive: Age != age
    - keywords reserved: if, for, class, None, True, ...
    - CONVENTION (snake_case): total_count, is_valid, student_name
    """
    import keyword
    print("'if' is keyword:", keyword.iskeyword("if"))
    print("'my_var' is keyword:", keyword.iskeyword("my_var"))

    _private = "leading underscore = internal by convention"
    MAX_SIZE = 100  # CONSTANT style (Python doesn't enforce it)
    print(_private)
    print("MAX_SIZE =", MAX_SIZE)


def main() -> None:
    print("--- basics: the 5 core types ---")
    basics()
    print("\n--- variables are names, not boxes ---")
    variables_are_names()
    print("\n--- type tools ---")
    type_tools()
    print("\n--- casting ---")
    casting()
    print("\n--- naming rules ---")
    naming_rules()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Create variables for your name, age, height and student status,
#    then print them with type() next to each.
# 2) Convert "7" + "5" (string concat) vs 7 + 5 (sum) — print both.
#    Explain the difference in one comment.
# 3) int("3.9") raises ValueError. Write code that handles it two ways:
#    (a) via float() first, (b) via round() then int().
# 4) Demonstrate aliasing: make a list, alias it, mutate through the
#    alias, and show the original changed. Then use `list(...)` to
#    make a copy and show it does NOT change.
# 5) Print a type table: for each of [1, 2.5, "x", True, None] print
#    the value and its type name in one aligned line each.
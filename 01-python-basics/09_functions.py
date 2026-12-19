# ─────────────────────────────────────────────────────────────
# 09_functions.py — الدوال: إعادة استخدام الكود
# ─────────────────────────────────────────────────────────────
# تعريف الدوال والوسائط والقيم الافتراضية، و *args و **kwargs،
# ونطاق المتغيرات (scope)، والدوال المجهولة lambda، والـ docstrings.
# ─────────────────────────────────────────────────────────────
"""
Functions — named, reusable blocks of logic.

def name(params) -> return_type:  ...  [return value]

A function without `return` returns None. Type hints are just
annotations (not enforced) — they document and help editors.
"""


def def_basics() -> None:
    """Parameters, arguments, return values."""

    def greet(name: str, punct: str = "!") -> str:
        # `punct` has a DEFAULT -> callers may omit it
        return f"Hello, {name}{punct}"

    print(greet("Sara"))            # default used
    print(greet("Sara", "?"))       # positional
    print(greet("Sara", punct=".")) # keyword argument (clearest)

    def no_return():                # returns None implicitly
        pass

    print("no_return() ->", no_return())

    # Multiple returns = one tuple:
    def min_max(nums: list[int]) -> tuple[int, int]:
        return min(nums), max(nums)     # (lo, hi) tuple under the hood

    print(min_max([4, 1, 9, 7]))
    lo, hi = min_max([4, 1, 9, 7])      # unpack the tuple
    print("lo:", lo, "hi:", hi)


def args_kwargs() -> None:
    """*args / **kwargs — flexible signatures.

    order: positional -> *args -> keyword -> **kwargs
    """

    def info(*args, **kwargs) -> None:
        print("  args  =", args)    # tuple of extra positionals
        print("  kwargs=", kwargs)  # dict of extra keywords

    info()
    info(1, 2, 3)
    info(1, mode="fast", verbose=True)

    # FORCING keyword-only args (everything after a * or *args):
    def train(x, *, lr=0.01, epochs=3):   # lr/epochs MUST be keywords
        return f"x={x} lr={lr} epochs={epochs}"

    print(train(100, lr=0.1))              # ✓
    # print(train(100, 0.1))               # ✗ TypeError

    # Unpacking INTO a call: *list and **dict reverse the process
    numbers = [5, 9, 2]
    print("max:", max(numbers))            # max([5,9,2]) equivalent
    config = {"lr": 0.1, "epochs": 5}
    print(train(100, **config))            # train(100, lr=0.1, epochs=5)


counter = 0   # module-level global


def scope_demo() -> None:
    """LEGB scope: Local -> Enclosing -> Global -> Built-in.

    A name ASSIGNED inside a function is local (unless `global`).
    Reading a global works; reassigning needs the `global` keyword.
    """

    def read_it():
        print("  reading global:", counter)   # ✓ read allowed

    def try_reassign():
        counter = 99   # ⚠ creates a LOCAL variable, no error
        return counter

    def real_reassign():
        global counter  # now we truly modify the global
        counter += 1

    read_it()
    print("  local shadow:", try_reassign(), "| global still:", counter)
    real_reassign()
    print("  after global stmt:", counter)


def lambdas() -> None:
    """lambda = anonymous single-expression function.

    Use for sort keys / callbacks — not for multi-line logic.
    """
    double = lambda n: n * 2
    print(double(21))

    students = [("sara", 95), ("ali", 88), ("noor", 91)]

    # sorted with key=lambda — THE most common use:
    by_name = sorted(students, key=lambda s: s[0])
    print(by_name)
    by_grade = sorted(students, key=lambda s: s[1], reverse=True)
    print(by_grade)

    # lambda inside max/min:
    print(max(students, key=lambda s: s[1]))


def docstrings_demo() -> None:
    """Docstrings document a function — help() and IDEs read them.

    Convention (Google style): one-line summary, blank line,
    Args/Returns sections. Accessible via __doc__ and help().
    """

    def normalize(scores: list[float]) -> list[float]:
        """Scale scores to the 0..1 range.

        Args:
            scores: raw scores, any positive values.

        Returns:
            Same-length list with each score divided by the max.
            Returns [] for empty input.
        """
        if not scores:
            return []
        top = max(scores)
        return [s / top for s in scores]

    print(normalize.__doc__.splitlines()[0])   # the summary line
    print(normalize([2, 4, 8]))


def main() -> None:
    print("--- def basics ---");    def_basics()
    print("\n--- *args / **kwargs ---"); args_kwargs()
    print("\n--- scope ---");        scope_demo()
    print("\n--- lambda ---");       lambdas()
    print("\n--- docstrings ---");   docstrings_demo()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Write describe(name, age=18, **kwargs) that prints the name,
#    age, and any extra keywords. Call it 3 different ways.
# 2) Write apply(fn, value) that calls fn(value) — pass in
#    str.upper, a lambda, and a built-in. (Functions are objects!)
# 3) Predict the output of the scope section if `global counter`
#    is REMOVED from real_reassign — run to verify, then restore.
# 4) Sort a list of dicts [{"name": "ali", "grade": 88}, ...] by
#    grade descending using key=lambda.
# 5) Write power(base, exp=2) that works for power(2), power(2, 3)
#    AND power(2, exp=5), and raise TypeError for negative exp.
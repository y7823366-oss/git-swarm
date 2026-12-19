# ─────────────────────────────────────────────────────────────
# 01_hello_world.py — أول سطر لك في بايثون
# ─────────────────────────────────────────────────────────────
# في هذا الملف تتعلم: تشغيل سكربت بايثون، دور الـ interpreter،
# دالة print ووسائطها (sep/end)، والتعليقات بأنواعها.
# شغّله بـ:  python 01_hello_world.py
# ─────────────────────────────────────────────────────────────
"""
Hello, World! — the very first program in every language.

HOW PYTHON RUNS YOUR CODE:
  1. You write source code in a .py file (human-readable text).
  2. The CPython *interpreter* parses it into bytecode.
  3. The bytecode is executed by a virtual machine, line by line.
  You rarely see any of this — but `python file.py` is doing it.

RUNNING A SCRIPT:
  $ python 01_hello_world.py        # from the folder
  $ python git-swarm/01-python-basics/01_hello_world.py  # from anywhere
"""


def say_hello() -> None:
    # print() sends text to stdout (usually your terminal).
    print("Hello, World!")


def print_variants() -> None:
    """print() is a function with useful arguments."""

    # --- sep: what goes BETWEEN arguments (default: one space) ---
    print("2026", "12", "19", sep="-")      # -> 2026-12-19

    # --- end: what goes AFTER (default: newline "\n") ---
    print("still on the same line...", end=" ")
    print("...same line!")

    # --- no arguments at all -> blank line ---
    print()

    # --- printing numbers and expressions works too ---
    print("2 + 2 =", 2 + 2)
    print(f"3 squared is {3 ** 2}")         # f-string: embed {expressions}


def comments_demo() -> None:
    """Comments are notes for humans; the interpreter ignores them.

    # This is a single-line comment (hash).
    # Use them to explain WHY, not just WHAT.
    """

    x = 10  # inline comment after code
    # x = 11  <- commenting out code temporarily (keep one around!)

    """
    Multi-line text in triple quotes...
    ...inside a function body technically IS a string expression,
    but conventionally people use it as a big comment.
    (A string as the FIRST statement of a module/function is a docstring.)
    """

    print("Comments: hash for one line, triple quotes for blocks.")
    print("x =", x)


def escape_sequences() -> None:
    r"""
    Backslash sequences inside strings:
      \n  newline          \t  tab
      \\  literal backslash  \' or \"  quote inside
    r"..." = raw string: backslashes are literal (paths, regex).
    """
    print("line one\nline two")      # \n -> سطر جديد
    print("col1\tcol2")              # \t -> مسافة تبويب
    print(r"raw path: C:\new\table") # raw -> بدون تفسير


def the_interpreter() -> None:
    """Interactive mode: run `python` with no file -> the REPL.

    >>> 2 + 2
    4
    >>> print("hi")
    hi

    REPL = Read, Evaluate, Print, Loop. Great for quick experiments;
    scripts (.py files) are for programs you keep and re-run.
    """
    import sys  # stdlib module: info about the Python runtime
    print("Python version:", sys.version.split()[0])
    print("Executable:", sys.executable.split("\\")[-1].split("/")[-1])


def main() -> None:
    say_hello()
    print("--- print() arguments ---")
    print_variants()
    print("--- comments ---")
    comments_demo()
    print("--- escape sequences ---")
    escape_sequences()
    print("--- your interpreter ---")
    the_interpreter()


if __name__ == "__main__":
    # Guard: this block runs ONLY when the file is executed directly
    # (not when imported as `import 01_hello_world`).
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Print your name, your city and today's date on THREE lines
#    using three print() calls.
# 2) Use ONE print call with sep=" | " to print: Python, 3.11, Course.
# 3) Predict then verify: what does print("a", "b", sep="", end="!")
#    print("c") output? Run it and explain.
# 4) Print a box like this using \n and spaces:
#       +-----+
#       |  hi |
#       +-----+
# 5) Write a tiny program: assign your name to a variable `name`,
#    then print(f"Hello, {name}!") — you'll need an f-string.
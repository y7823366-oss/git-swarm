# ─────────────────────────────────────────────────────────────
# 12_mini_project.py — 🏆 المشروع الصغير: سجل درجات الطلاب
# ─────────────────────────────────────────────────────────────
# مشروع يجمع كل ما تعلمته في الموديول: قواميس وقوائم ودوال
# وcomprehensions ومعالجة أخطاء، يطبع تقرير درجات كامل.
# شغّله:  python 12_mini_project.py
# ─────────────────────────────────────────────────────────────
"""
Student Grade Book — mini project combining Module 01.

Uses: functions (09), dicts/lists/tuples (07,08), comprehensions
(10), error handling (11), f-string reports (03), math stats (04).

Run it directly to see the auto-demo; call the functions yourself
in a REPL to experiment.
"""

from __future__ import annotations


class StudentError(Exception):
    """Base error for the grade book (file 11 pattern)."""


class UnknownStudentError(StudentError):
    def __init__(self, name: str):
        super().__init__(f"unknown student: {name!r}")
        self.name = name


# ── data "tables": name -> list of grades ─────────────────────
GRADE_BOOK: dict[str, list[float]] = {}


def add_student(name: str) -> None:
    """Register a student (idempotent: re-adding keeps grades)."""
    key = name.strip().lower()
    GRADE_BOOK.setdefault(key, [])


def add_grade(name: str, grade: float) -> float:
    """Validate then record one grade. Returns the stored grade."""
    if not 0 <= grade <= 100:
        raise ValueError(f"{name}: grade must be 0..100, got {grade}")
    key = name.strip().lower()
    if key not in GRADE_BOOK:
        raise UnknownStudentError(name)
    GRADE_BOOK[key].append(grade)
    return grade


def _student_grades(name: str) -> list[float]:
    """EAFP lookup — raises UnknownStudentError if missing."""
    try:
        return GRADE_BOOK[name.strip().lower()]
    except KeyError:
        raise UnknownStudentError(name) from None   # chain cleanup


def average(name: str) -> float:
    grades = _student_grades(name)
    if not grades:
        return 0.0
    return sum(grades) / len(grades)


def letter(grade: float) -> str:
    """Numeric grade -> letter (if/elif chain, file 05)."""
    if grade >= 90: return "A"
    if grade >= 80: return "B"
    if grade >= 70: return "C"
    if grade >= 60: return "D"
    return "F"


def class_stats() -> dict[str, float]:
    """Whole-class statistics via comprehensions + math."""
    all_grades = [g for grades in GRADE_BOOK.values() for g in grades]
    if not all_grades:
        return {"students": 0, "avg": 0.0, "high": 0.0, "low": 0.0}
    return {
        "students": len(GRADE_BOOK),
        "avg": sum(all_grades) / len(all_grades),
        "high": max(all_grades),
        "low": min(all_grades),
    }


def rank() -> list[tuple[str, float]]:
    """Students ranked by average (lambda sort key, file 09)."""
    ranked = [(name, average(name)) for name in GRADE_BOOK]
    return sorted(ranked, key=lambda row: row[1], reverse=True)


def print_report() -> None:
    """Pretty report — f-string formatting doing the heavy lifting."""
    stats = class_stats()
    width = 58
    print("=" * width)
    print(f"{'📊  STUDENT GRADE BOOK — REPORT':^{width}}")
    print("=" * width)
    print(f"{'student':<12}{'grades':<24}{'avg':>7}{'  ':>2}{'letter':>6}")
    print("-" * width)

    for name, avg in rank():
        grades = GRADE_BOOK[name]
        shown = ", ".join(f"{g:g}" for g in grades)
        print(f"{name:<12}{shown:<24}{avg:>7.2f}  {letter(avg):>6}")

    print("-" * width)
    print(f"students: {stats['students']}   "
          f"class avg: {stats['avg']:.2f}   "
          f"high: {stats['high']:g}   low: {stats['low']:g}")
    print("=" * width)


def demo() -> None:
    """Seed data, show errors working, then print the report."""

    # seed the book:
    for student in ["Sara", "Ali", "Noor"]:
        add_student(student)

    for name, grade in [("Sara", 95), ("Sara", 88), ("Sara", 92),
                        ("Ali", 74), ("Ali", 81),
                        ("Noor", 67), ("Noor", 59), ("Noor", 71)]:
        add_grade(name, grade)

    # demonstrate the error handling (file 11):
    print("--- error handling demo ---")
    for name, grade in [("Sara", 105), ("Ghost", 90)]:
        try:
            add_grade(name, grade)
        except UnknownStudentError as e:
            print(f"  StudentError: {e}")
        except ValueError as e:
            print(f"  ValueError: {e}")

    print()
    print_report()

    # quick REPL-style extras:
    print("\nextra queries:")
    print("  top student :", rank()[0])
    print("  Sara's avg  :", f"{average('Sara'):.2f}")
    print("  grade spread:", {n: (min(GRADE_BOOK[n]), max(GRADE_BOOK[n]))
                              for n in GRADE_BOOK})


def main() -> None:
    demo()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Add remove_grade(name, index) and a drop_worst(name) that
#    drops each student's lowest grade before averaging.
# 2) Add median(name) using sorted() — for even counts average
#    the middle two (hint: statistics.median does this for you).
# 3) Add a pass-rate: % of ALL grades >= 60, as a formatted line
#    in the report footer.
# 4) Extend letter() to handle +/- grades (e.g. 87 -> "B+").
# 5) Make GRADE_BOOK save/load to a simple text file with
#    open()/json — one line per student: "name, g1 g2 g3".
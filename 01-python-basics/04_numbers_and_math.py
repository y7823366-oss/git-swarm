# ─────────────────────────────────────────────────────────────
# 04_numbers_and_math.py — الأرقام والرياضيات
# ─────────────────────────────────────────────────────────────
# العمليات الحسابية كلها بما فيها // و % و **، ودوال round و divmod،
# ووحدة math (أسس، لوغاريتمات، ثوابت)، مع لمحة عن cmath و
# مشكلة دقة الأرقام العشرية float التي treffenك في ML لاحقًا.
# ─────────────────────────────────────────────────────────────
"""
Numbers & Math — int, float, and the stdlib `math` module.

int  = arbitrary precision (10**100 is fine, just slower/bigger)
float = IEEE-754 double: fast, but only ~15-17 significant digits.
Operator order: ** > unary > * / // % > + -  (parenthesize to be safe!)
"""


def arithmetic() -> None:
    """Seven arithmetic operators on two ints."""
    a, b = 17, 5
    print(f"{a} + {b} = {a + b}")    # addition
    print(f"{a} - {b} = {a - b}")    # subtraction
    print(f"{a} * {b} = {a * b}")    # multiplication
    print(f"{a} / {b} = {a / b}")    # TRUE division -> always float!
    print(f"{a} // {b} = {a // b}")  # floor division -> int part
    print(f"{a} % {b} = {a % b}")    # modulo (remainder)
    print(f"{a} ** {b} = {a ** b}")  # exponent (also: 2**0.5 = sqrt)

    # divmod = (a // b, a % b) in one call
    print("divmod:", divmod(a, b))

    # % tricks: parity and "every nth item"
    print("7 is even?", 7 % 2 == 0)
    print("every 3rd: i%3==0 ->", [i for i in range(10) if i % 3 == 0])


def rounding() -> None:
    """round() uses banker's rounding (round half to EVEN)."""
    print(round(2.5), round(3.5), round(2.675, 2))
    # 2.5 -> 2 because 2 is even! (IEEE-754 rule, not a bug)
    print(f"{round(2.675, 2)}  <- binary float surprises you here")


def float_precision() -> None:
    """The #1 float gotcha in all of computing (and in ML!)."""
    print(0.1 + 0.2)            # 0.30000000000000004  😱
    print(0.1 + 0.2 == 0.3)     # False! never == floats directly
    print(round(0.1 + 0.2, 2) == 0.3)          # True (for display)
    print(abs((0.1 + 0.2) - 0.3) < 1e-9)       # True (epsilon compare)

    # Why: 0.1 has no exact binary representation (like 1/3 in decimal).
    print(f"0.1 exact-ish: {0.1:.20f}")

    # Big ints are EXACT — Python grows them:
    print(2 ** 100)             # a 31-digit int, no overflow!


def math_module() -> None:
    """`import math` — the standard math toolbox (stdlib)."""
    import math

    print(math.pi, math.e, math.tau)          # constants
    print(math.sqrt(2), math.inf)
    print(math.pow(2, 10), 2 ** 10)           # same result here
    print(math.floor(3.7), math.ceil(3.2))    # 3, 4
    print(math.log(math.e), math.log10(100))  # 1, 2
    print(math.factorial(6), math.gcd(48, 18))
    print(math.comb(52, 5))                   # combinations (poker hands)
    print(math.isclose(0.1 + 0.2, 0.3))       # the RIGHT epsilon compare

    # angles: sin/cos use RADIANS
    print(math.sin(math.pi / 2), math.degrees(math.pi))  # 1.0, 180.0


def cmath_and_more() -> None:
    """cmath: same API as math but works with COMPLEX numbers.

    math.sqrt(-1) raises ValueError; cmath.sqrt(-1) -> 1j.
    You'll meet this again in numpy/ML (eigenvectors, FFT...).
    """
    import cmath
    import math
    print(cmath.sqrt(-1))                 # 1j
    print(cmath.exp(math.pi * 1j))        # ≈ -1+0j  (Euler's identity)

    # decimal module: EXACT decimal arithmetic (money!)
    from decimal import Decimal, ROUND_HALF_UP
    total = Decimal("0.1") + Decimal("0.2")
    print("Decimal:", total, "| rounded:",
          total.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def main() -> None:
    print("--- arithmetic ---");   arithmetic()
    print("\n--- rounding ---");    rounding()
    print("\n--- float precision ---"); float_precision()
    print("\n--- math module ---"); math_module()
    print("\n--- cmath & decimal ---"); cmath_and_more()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Without running: predict 7 // 2, -7 // 2, 7 % -2, -7 % 2.
#    Then verify. (Floor division always rounds toward -inf!)
# 2) Swap two variables a, b using ONE tuple assignment line.
# 3) Write seconds_to_hms(3661) -> ("1h", "1m", "1s") using // and %.
# 4) Check if 97 is prime using a loop and the % operator
#    (hint: test divisors up to int(sqrt(n)) with math.isqrt).
# 5) Show that 0.1*3 != 0.3 with ==, then fix it BOTH ways:
#    round() compare and math.isclose().
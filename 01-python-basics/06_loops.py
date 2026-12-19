# ─────────────────────────────────────────────────────────────
# 06_loops.py — الحلقات: for و while وتكرار العناصر
# ─────────────────────────────────────────────────────────────
# حلقة for مع range و enumerate و zip، حلقة while بشروطها،
# وأدوات التحكم break و continue و else المرتبط بالحلقة.
# ─────────────────────────────────────────────────────────────
"""
Loops — repeating work.

for  = iterate over any ITERABLE (list, str, dict, range, ...)
while = repeat as long as a condition is true
Both support break (exit), continue (next round) and else
(else runs only if NO break happened — rarely used, but here!).
"""


def for_basics() -> None:
    """range(stop) / range(start, stop, step) — lazy number sequence."""
    for i in range(5):            # 0..4
        print(i, end=" ")
    print()
    for i in range(2, 11, 3):     # 2, 5, 8
        print(i, end=" ")
    print()
    for i in range(5, 0, -1):     # countdown 5..1
        print(i, end=" ")
    print("\nlen(range(1, 1_000_000)) =", len(range(1, 1_000_000)))


def iterate_anything() -> None:
    """for works on ANY iterable, not just numbers."""
    for ch in "abc":                       # strings
        print(ch, end=" ")
    print()
    for fruit in ["apple", "fig"]:         # lists
        print(fruit, end=" ")
    print()


def enumerate_zip() -> None:
    """enumerate: index+value. zip: pair up sequences."""
    names = ["ali", "sara", "noor"]

    for i, name in enumerate(names, start=1):   # start=1 -> 1-based
        print(f"{i}. {name}")

    scores = [95, 88, 72]
    for name, score in zip(names, scores):      # stop at shortest!
        print(f"{name:>5} -> {score}")
    # zip pairs element-wise; extra items are dropped:
    print(list(zip([1, 2, 3], ["a", "b"])))     # [(1,'a'), (2,'b')]


def while_loop() -> None:
    """while: repeat while condition holds. Use when you don't know
    the number of iterations up front (e.g. retry until success)."""
    n = 3
    while n > 0:
        print("countdown:", n)
        n -= 1                 # n = n - 1 (forget this -> infinite loop)
    print("liftoff!")

    # Classic: find first power of 2 over 1000
    p = 1
    while p < 1000:
        p *= 2
    print("first power of 2 >= 1000:", p)


def control_flow() -> None:
    """break / continue / else on loops."""
    print("-- break: stop at first even --")
    for n in [1, 3, 4, 5]:
        if n % 2 == 0:
            print("first even:", n)
            break

    print("-- continue: skip negatives --")
    for n in [1, -2, 3, -4]:
        if n < 0:
            continue           # skip to next iteration
        print("kept:", n)

    print("-- loop else: runs if NO break --")
    for needle, haystack in [(7, range(10)), (7, [1, 2, 3])]:
        for x in haystack:
            if x == needle:
                print(f"{needle} found")
                break
        else:
            print(f"{needle} NOT found (no break happened)")


def nested_and_patterns() -> None:
    """Nested loops & a multiplication table — loops inside loops."""
    for row in range(1, 4):
        line = ""
        for col in range(1, 4):
            line += f"{row * col:>3}"
        print(line)

    # sum / max / any / all consume iterables (mini built-ins tour)
    nums = [4, 8, 15, 16, 23, 42]
    print("sum:", sum(nums), "max:", max(nums))
    print("any > 20:", any(n > 20 for n in nums))   # True
    print("all > 20:", all(n > 20 for n in nums))   # False


def main() -> None:
    print("--- for + range ---");      for_basics()
    print("\n--- iterate anything ---"); iterate_anything()
    print("\n--- enumerate & zip ---");  enumerate_zip()
    print("\n--- while ---");           while_loop()
    print("\n--- break/continue/else ---"); control_flow()
    print("\n--- nested loops ---");    nested_and_patterns()


if __name__ == "__main__":
    main()


# 🏋️ EXERCISES
# ────────────
# 1) Print the triangle:
#       *
#       **
#       ***
#       ****
#    using a nested for loop.
# 2) Sum all even numbers in range(1, 101) with a for loop,
#    then again with one sum() + generator expression.
# 3) Use while to reverse digits: 1234 -> 4321 (hint: n % 10, n //= 10).
# 4) Given names and ages lists, use zip to print only the first
#    two students even though names is longer — then fix it with
#    zip(names, ages, strict=False) and explain.
# 5) Write guess_check(target): loop with while True over a fixed
#    list of guesses, break when matched, use loop-else to report
#    "never found".
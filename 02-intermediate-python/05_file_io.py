# ============================================================================
# 05 - File I/O: txt, JSON, CSV & pathlib
# ============================================================================
# الدرس الخامس: تخزين البيانات — ملفات نصية، JSON (للسكريبتات و APIs)،
# و CSV (للجداول). نستخدم pathlib بدل s/open القديمة، و with open حتى
# يُغلق الملف تلقائيًا. هذا الدرس هو أساس مشروع الـ Task Manager (13).
# ============================================================================

import csv
import json
from pathlib import Path

DATA_DIR = Path("demo_data")     # مجلد عملنا — يُنشأ ويُمسح تلقائيًا


def demo_text_files() -> None:
    """open() مع أنماط الكتابة المختلفة."""
    print("=== Text files ===")
    path = DATA_DIR / "notes.txt"          # pathlib يبني المسار بـ /

    # "w" = write: ينشئ أو يمسح المحتوى القديم!
    with open(path, "w", encoding="utf-8") as f:
        f.write("Line one: hello\n")
        f.write("Line two: عالم بايثون\n")

    # "a" = append: يضيف آخر الملف دون مسح
    with open(path, "a", encoding="utf-8") as f:
        f.write("Line three: appended!\n")

    # "r" = read — ثلاث طرق للقراءة
    with open(path, "r", encoding="utf-8") as f:
        whole = f.read()                   # كل المحتوى كـ string واحد
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()              # list من الأسطر (مع \n)
    with open(path, "r", encoding="utf-8") as f:
        first_two = [next(f) for _ in range(2)]  # lazy — سطرًا سطرًا

    print(f"read()  length → {len(whole)} chars")
    print(f"readlines()    → {len(lines)} lines")
    print(f"Last line      → {lines[-1].strip()}")
    print(f"path exists?   → {path.exists()}  size={path.stat().st_size}B")

    # pathlib: read_text/write_text اختصار مفيد
    path.write_text(" overwritten\n", encoding="utf-8")
    print(f"After write_text → {path.read_text().strip()!r}")


def demo_json() -> None:
    """JSON: التنسيق الأكثر استخدامًا مع LLM APIs و config files."""
    print("\n=== JSON ===")
    path = DATA_DIR / "users.json"

    users = [
        {"id": 1, "name": "Ali",   "score": 91.5, "tags": ["nlp", "vision"]},
        {"id": 2, "name": "Sara",  "score": 88.0, "tags": ["nlp"]},
        {"id": 3, "name": "Omar",  "score": 95.25, "tags": ["cv", "rl"]},
    ]

    # dump = من python إلى ملف | load = من ملف إلى python
    with open(path, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2, ensure_ascii=False)
    print(f"Wrote {path} ({path.stat().st_size} bytes)")

    with open(path, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    print(f"Type after load → {type(loaded).__name__}")
    best = max(loaded, key=lambda u: u["score"])
    print(f"Top scorer → {best['name']} ({best['score']})")

    # json.dumps/loadN بدون ملف: تحويل string مباشرة (APIs responses!)
    raw = '{"model": "llama", "tokens": 128}'
    print(f"json.loads → {json.loads(raw)['model']}, "
          f"{json.loads(raw)['tokens']} tokens")


def demo_csv() -> None:
    """CSV module: جداول header + rows (وليس pandas)."""
    print("\n=== CSV ===")
    path = DATA_DIR / "grades.csv"

    rows = [
        ["name", "subject", "grade"],
        ["Ali", "Math", 95],
        ["Sara", "Math", 88],
        ["Ali", "Physics", 79],
        ["Omar", "Math", 91],
    ]

    # newline="" ضروري مع csv لتفادي أسطر فارغة على Windows
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)              # أول سطر = العناوين
        data = list(reader)
    print(f"Header → {header}")
    print(f"Rows   → {len(data)}, first = {data[0]}")

    # DictReader: كل صف becomes dict — أفضل مع header
    with open(path, "r", newline="", encoding="utf-8") as f:
        dict_rows = list(csv.DictReader(f))
    ali_math = next(r for r in dict_rows
                    if r["name"] == "Ali" and r["subject"] == "Math")
    print(f"Ali Math grade (as str!) → {ali_math['grade']}")
    print(f"Converted to float       → {float(ali_math['grade'])}")


def demo_pathlib() -> None:
    """pathlib: الكائن الحديث بدل strings للمسارات."""
    print("\n=== pathlib quick tour ===")
    p = DATA_DIR / "users.json"
    print(f"p.name      → {p.name}")
    print(f"p.suffix    → {p.suffix}")
    print(f"p.stem      → {p.stem}")
    print(f"p.parent    → {p.parent}")
    print(f"glob *.csv  → {[f.name for f in DATA_DIR.glob('*.csv')]}")


def cleanup() -> None:
    for f in DATA_DIR.glob("*"):
        f.unlink()
    DATA_DIR.rmdir()


def main() -> None:
    print("######## 05 - FILE I/O ########\n")
    DATA_DIR.mkdir(exist_ok=True)
    try:
        demo_text_files()
        demo_json()
        demo_csv()
        demo_pathlib()
    finally:
        cleanup()
    print("\n✅ with-open closes files | JSON for data | CSV for tables")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اقرأ notes.txt سطرًا سطرًا بـ for line in f (وليس readlines)
#    واطبع عدد الأسطر وعدد الكلمات في كل سطر.
#
# 2) احفظ قاموس إعدادات {lr: 0.001, epochs: 10, model: "llama3"} في
#    config.json ثم اقرؤه وطبع lr مضروبًا في 1000.
#
# 3) اكتب CSV فيه 3 مواد و 5 طلاب، ثم احسب متوسط كل مادة
#    (تذكّر: قيم CSV نصوص → حوّلها بـ float/int).
#
# 4) اكسر عمداً: اكتب ملفًا غير صالح json (مثل "hello{") وحاول json.load
#    والتقط استثناء json.JSONDecodeError برسمي message.
#
# 5) استخدم pathlib فقط (بدون open) لنسخ users.json إلى backup.json
#    (تلميح: read_text() ثم write_text()).
# ============================================================================

if __name__ == "__main__":
    main()
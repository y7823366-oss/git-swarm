# ============================================================================
# 13 - Mini Project: Task Manager CLI (المشروع الختامي)
# ============================================================================
# المشروع الختامي يجمع كل الموديول: OOP (Task + TaskManager)، dataclass،
# context manager مخصص، JSON persistence مع error handling، modules،
# generators (filter)، و CLI loop.
#
# التشغيل:
#   python 13_mini_project.py           → تفاعلي (add/list/done/rm/save)
#   python 13_mini_project.py --demo    → سيناريو جاهز بدون إدخال
# ============================================================================

import json
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path

DB_FILE = Path("tasks.json")


# ============================================================================
# Domain model — dataclass (درس 02)
# ============================================================================
@dataclass
class Task:
    """Single task. id يُدار من TaskManager."""
    title: str
    priority: str = "medium"            # low / medium / high
    done: bool = False
    created_at: str = field(default_factory=lambda:
                            time.strftime("%Y-%m-%d %H:%M"))

    def to_dict(self) -> dict:
        return asdict(self)             # dataclass → dict مباشرة


# ============================================================================
# Manager — OOP + persistence + errors (دروس 01، 03، 05)
# ============================================================================
class TaskManager:
    """In-memory manager with JSON persistence.
    Composition: Manager HAS-A list of Tasks (درس 03 — has-a)."""

    PRIORITIES = ("low", "medium", "high")

    def __init__(self, db: Path = DB_FILE):
        self.db_path = db
        self._tasks: dict[int, Task] = {}
        self._next_id = 1
        self.load()                       # نحمّل عند البداية إن وُجد ملف

    # ---------- core operations ----------
    def add(self, title: str, priority: str = "medium") -> int:
        if not title.strip():
            raise ValueError("Title cannot be empty")
        if priority not in self.PRIORITIES:
            raise ValueError(f"priority must be one of {self.PRIORITIES}")
        task_id = self._next_id
        self._tasks[task_id] = Task(title=title.strip(), priority=priority)
        self._next_id += 1
        return task_id

    def get(self, task_id: int) -> Task:
        if task_id not in self._tasks:
            raise KeyError(f"No task with id {task_id}")
        return self._tasks[task_id]

    def complete(self, task_id: int) -> Task:
        task = self.get(task_id)
        task.done = True
        return task

    def remove(self, task_id: int) -> Task:
        return self._tasks.pop(task_id)  # KeyError من get لو مفقود

    def pending(self):
        """Generator (درس 06): lazy — لا نبني قائمة وسطية."""
        for task in self._tasks.values():
            if not task.done:
                yield task

    def report(self) -> str:
        done = sum(1 for t in self._tasks.values() if t.done)
        return f"{done}/{len(self._tasks)} done"

    # ---------- display ----------
    def list_all(self) -> None:
        if not self._tasks:
            print("  (no tasks yet)")
            return
        order = {"high": 0, "medium": 1, "low": 2}   # ترتيب بالـ priority
        tasks = sorted(self._tasks.values(), key=lambda t: order[t.priority])
        for t in tasks:
            mark = "✔" if t.done else " "
            print(f"  [{t_id(self, t):>2}] {mark} {t.priority:<6} | "
                  f"{t.title}  ({t.created_at})")

    # ---------- persistence (درس 05) with error handling ----------
    def save(self) -> None:
        with atomic_save(self.db_path) as f:          # CM من درس 08
            payload = {
                "next_id": self._next_id,
                "tasks": {str(i): t.to_dict()
                          for i, t in self._tasks.items()},
            }
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def load(self) -> None:
        if not self.db_path.exists():
            return                                     # أول تشغيل — طبيعي
        try:
            with self.db_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  ⚠ corrupt {self.db_path} ({e.msg}) — starting fresh")
            return
        self._next_id = payload["next_id"]
        for key, data in payload["tasks"].items():
            self._tasks[int(key)] = Task(**data)


def t_id(mgr: TaskManager, task: Task) -> int:
    """بحث عن id الكائن (O(n) — مقبولة لمشروع صغير)."""
    return next(i for i, t in mgr._tasks.items() if t is task)


# ============================================================================
# Custom context manager (درس 08): atomic-ish save مع قياس
# ============================================================================
@contextmanager
def atomic_save(path: Path):
    """يقيس زمن الحفظ ويغلق الملف حتى لو فشل json.dump."""
    start = time.perf_counter()
    f = open(path, "w", encoding="utf-8")
    try:
        yield f
    finally:
        f.close()
        print(f"  [saved in {(time.perf_counter() - start) * 1000:.1f}ms]")


# ============================================================================
# CLI
# ============================================================================
def handle(mgr: TaskManager, line: str) -> None:
    """تفسير أمر واحد — كل الأخطاء هنا تُمسك ولا تُسقط البرنامج."""
    parts = line.split(maxsplit=2)
    cmd = parts[0].lower() if parts else ""
    try:
        if cmd == "add":
            _, title = parts[0], parts[1]
            prio = parts[2] if len(parts) > 2 else "medium"
            tid = mgr.add(title, prio)
            print(f"  + task #{tid} added")
        elif cmd == "list":
            mgr.list_all()
        elif cmd == "done":
            mgr.complete(int(parts[1]))
            print(f"  ✔ task #{parts[1]} completed")
        elif cmd == "rm":
            t = mgr.remove(int(parts[1]))
            print(f"  - removed: {t.title}")
        elif cmd == "pending":
            for t in mgr.pending():
                print(f"    • {t.title} [{t.priority}]")
        elif cmd == "save":
            mgr.save()
        elif cmd in ("help", "?"):
            print("  add <title> [prio] | list | done <id> | rm <id> | "
                  "pending | save | quit")
        else:
            raise ValueError(f"Unknown command: {cmd!r}")
    except (ValueError, KeyError, IndexError) as e:
        print(f"  ⚠ {e}")


def run_demo() -> None:
    """سيناريو جاهز: python 13_mini_project.py --demo"""
    mgr = TaskManager()
    script = [
        "add Buy groceries",
        "add Finish module 02 high",
        "add Water plants low",
        "done 1",
        "list",
        "add Broken task high",
        "rm 4",
        "pending",
        "save",
        "bogus command",       # خطأ مقصود — error handling
        "add Empty title",     # خطأ مقصود
        "quit",
    ]
    for line in script:
        print(f"> {line}")
        handle(mgr, line)
    print(f"\nReport: {mgr.report()}")
    DB_FILE.unlink(missing_ok=True)   # تنظيف


def main() -> None:
    print("######## 13 - MINI PROJECT: TASK MANAGER ########")
    if "--demo" in sys.argv:
        run_demo()
        return
    mgr = TaskManager()
    print(f"Loaded {len(mgr._tasks)} tasks. Type 'help' for commands.\n")
    while True:
        try:
            line = input("task> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        handle(mgr, line)
        if line.lower() in ("quit", "exit"):
            break
    print(mgr.report())


# ============================================================================
# 🏋️ EXERCISES (تمارين المشروع — وسّع الكود بنفسك)
# ----------------------------------------------------------------------------
# 1) أضف أمر `due <id> YYYY-MM-DD`: حقل due جديد في Task مع
#    default=None، و `list` يعرض المهام المتأخرة بعلامة ⚠.
#
# 2) أضف أمر `search <word>`: generator يُرجع المهام التي تحتوي الكلمة
#    (استخدم next/filter بدل قائمة).
#
# 3) اكتب اختبارات pytest لـ TaskManager (ملف 14 خاص بك!):
#    add/complete/remove/pending + حفظ وتحميل من ملف مؤقت (tmp_path
#    fixture من pytest).
#
# 4) أضف decorator باسم `@undoable` (درس 07) يلتقط آخر عملية add/rm
#    ويعيد الأمر الجديد `undo`.
#
# 5) اجعل save ذكيًا: احفظ نسخة احتياطية tasks.backup.json قبل
#    كل كتابة (انسخ بـ pathlib ثم اكتب).
# ============================================================================

if __name__ == "__main__":
    main()
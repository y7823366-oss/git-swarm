# ============================================================================
# 02 - Dataclasses & Dunder (Magic) Methods
# ============================================================================
# الدرس الثاني: @dataclass يختصر لك __init__ و __repr__ و __eq__ بسطر واحد.
# الدوال السحرية (__len__, __add__...) تجعل كائنك يتكلم مثل الأنواع المدمجة:
# len(obj)، obj1 + obj2، obj == obj2 — وهذه نفس آليات PyTorch و NumPy.
# ============================================================================

from dataclasses import dataclass, field


# ============================================================================
# Part 1: @dataclass
# ============================================================================
@dataclass
class Point:
    """Plain class → dataclass. Same thing, ~20 fewer lines.
    ملاحظة: type hints إجبارية عمليًا في الـ dataclass."""
    x: float
    y: float
    label: str = "p"                    # default value

    def distance(self) -> float:
        return (self.x ** 2 + self.y ** 2) ** 0.5


@dataclass(frozen=True)                 # frozen = immutable (like a tuple)
class Config:
    """Immutable dataclass: خطأ شائع في الدوال السحرية؟ frozen يحل مشكلة
    hashability — مفيد لـ models مثل LlamaConfig في المكتبات."""
    learning_rate: float
    batch_size: int


@dataclass
class Team:
    """field(default_factory=...) للقوائم — بدونه تتشارك نفس القائمة!
    (هذا أشهر bug في الـ dataclasses)"""
    name: str
    members: list[str] = field(default_factory=list)

    def add(self, member: str) -> None:
        self.members.append(member)


def demo_dataclass() -> None:
    print("=== @dataclass ===")
    p = Point(3.0, 4.0)
    print(f"p            = {p}")          # __repr__ جاهز تلقائيًا
    print(f"p.distance() = {p.distance()}")
    print(f"p == Point(3.0, 4.0, 'p') ? {p == Point(3.0, 4.0)}")  # __eq__ جاهز

    cfg = Config(learning_rate=0.001, batch_size=32)
    print(f"cfg = {cfg}")
    try:
        cfg.batch_size = 64
    except Exception as e:
        print(f"frozen! → {type(e).__name__}: {e}")

    a, b = Team("Red"), Team("Blue")
    a.add("Ali")
    print(f"Red={a.members}  Blue={b.members}")   # [] وليست ['Ali'] — factory!


# ============================================================================
# Part 2: Dunder methods — الدوال السحرية
# ============================================================================
class Vector:
    """2D vector يدوي لنتأكد ماذا يحدث تحت الغطاء."""

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def __repr__(self) -> str:
        """لللمبرمِج (debugging) — يجب أن يكون فريدًا وقابلًا لإعادة التنفيذ."""
        return f"Vector({self.x}, {self.y})"

    def __str__(self) -> str:
        """للمستخدم النهائي (print) — نص مقروء."""
        return f"({self.x}, {self.y})"

    def __eq__(self, other: object) -> bool:
        """== : نعيد NotImplemented لو الطرف الآخر غريب (best practice)."""
        if isinstance(other, Vector):
            return self.x == other.x and self.y == other.y
        return NotImplemented

    def __add__(self, other: "Vector") -> "Vector":
        """+ : v1 + v2 يستدعي v1.__add__(v2)."""
        if isinstance(other, Vector):
            return Vector(self.x + other.x, self.y + other.y)
        return NotImplemented

    def __len__(self) -> int:
        """len(v) — هنا عدد المكوّنات (مثال بسيط)."""
        return 2

    def __getitem__(self, index: int):
        """v[0] → يفتح باب unpacking loops و zip مع الكائن."""
        return (self.x, self.y)[index]

    def __mul__(self, k: float) -> "Vector":
        """v * 3 → scalar multiplication (تخيلها في embeddings)."""
        return Vector(self.x * k, self.y * k)

    def __abs__(self) -> float:
        """abs(v) → الطول (magnitude)."""
        return (self.x ** 2 + self.y ** 2) ** 0.5


def demo_dunders() -> None:
    print("\n=== Dunder / magic methods ===")
    v1, v2 = Vector(1, 2), Vector(3, 4)

    print(f"print(v1)     → {v1}")          # __str__
    print(f"repr([v1,v2]) → {[v1, v2]}")    # list تستخدم __repr__ للعناصر
    print(f"v1 == v2      → {v1 == v2}")    # __eq__
    print(f"v1 + v2       → {v1 + v2}")     # __add__
    print(f"v2 * 3        → {v2 * 3}")      # __mul__
    print(f"len(v1)       → {len(v1)}")     # __len__
    print(f"v2[1]         → {v2[1]}")       # __getitem__
    print(f"abs(v2)       → {abs(v2)}")     # __abs__

    # unpacking عبر __getitem__
    x, y = v2
    print(f"unpack: x={x}, y={y}")

    # مقارنة مع dataclass نسخة من نفس الفكرة
    print(f"Point repr is auto → {Point(1, 2)}")


def main() -> None:
    print("######## 02 - DATACLASSES & DUNDERS ########\n")
    demo_dataclass()
    demo_dunders()
    print("\n✅ Dunders =operators as methods. + is really __add__.")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) حوّل كلاس Point اليدوي (لو كتبته بنفسك) إلى @dataclass وقارن عدد الأسطر.
#
# 2) أضف إلى Vector الدوال: __sub__ للطرح، و __rmul__ بحيث يعمل 3 * v
#    (تخيل: Python يبدأ بـ __mul__ ثم يجرّب __rmul__).
#
# 3) أضف __hash__ لـ Point (dataclass frozen) وجرّبه في set:
#    {Point(1,2), Point(1,2)} كم عنصرًا؟ ولماذا؟
#
# 4) اكتب كلاس Temperature(celsius) مع __str__ يعرض "25°C"، و __lt__ و
#    __gt__ للمقارنة، ثم رتّب قائمة من 5 درجات بـ sorted().
#
# 5) بحث ذاتي: ماذا تفعل __call__؟ أضفها لـ Vector بحيث v(3) تعيد (x*3, y*3).
# ============================================================================

if __name__ == "__main__":
    main()
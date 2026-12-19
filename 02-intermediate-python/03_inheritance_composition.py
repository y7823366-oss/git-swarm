# ============================================================================
# 03 - Inheritance & Composition (الوراثة والتركيب)
# ============================================================================
# الدرس الثالث: الوراثة (is-a) تجعل كلاسًا يرث من آخر — مثل Dog من Animal.
# التركيب (has-a) يجعل الكلاس يحتوي كائنات أخرى — مثل Car يحتوي Engine.
# القاعدة الذهبلة: "استخدم الوراثة فقط إذا كان الك relationship حقيقيًا is-a".
# ============================================================================


# ============================================================================
# Part 1: Inheritance & super()
# ============================================================================
class Animal:
    """Base class (parent). الوراثة: Child يرث كل methods الأب."""

    def __init__(self, name: str):
        self.name = name

    def speak(self) -> str:
        raise NotImplementedError("Subclasses must implement speak()")

    def describe(self) -> str:
        """Shared behavior — أي子类 يستفيد منها مجانًا."""
        return f"{self.name} the {type(self).__name__}: {self.speak()}"


class Dog(Animal):
    """Dog IS-A Animal. نرث __init__ و describe ونكتب speak فقط."""

    def speak(self) -> str:
        return "Woof!"


class Cat(Animal):
    def __init__(self, name: str, indoor: bool):
        super().__init__(name)          # super() = استدعاء __init__ الأب
        self.indoor = indoor

    def speak(self) -> str:
        return "Meow!"

    def info(self) -> str:
        return f"{self.name} indoor={self.indoor}"


def demo_inheritance() -> None:
    print("=== Inheritance & super() ===")
    pets: list[Animal] = [Dog("Rex"), Cat("Luna", indoor=True)]
    for pet in pets:
        print(pet.describe())           # polymorphism: نفس النداء، سلوك مختلف

    dog = pets[0]
    print(f"issubclass(Dog, Animal) → {issubclass(Dog, Animal)}")
    print(f"isinstance(dog, Animal) → {isinstance(dog, Animal)}")
    print(f"Dog MRO → {[c.__name__ for c in Dog.__mro__]}")


# ============================================================================
# Part 2: MRO — Method Resolution Order (الماسة diamond)
# ============================================================================
class A:
    def hello(self) -> str: return "A"

class B(A):
    def hello(self) -> str: return "B"

class C(A):
    def hello(self) -> str: return "C"

class D(B, C):
    """الماس (diamond): D ترث من B و C وكلتاهما من A.
    من يستدعى D().hello()؟ الجواب: MRO = [D, B, C, A] → B!"""

def demo_mro() -> None:
    print("\n=== MRO (diamond problem) ===")
    print(f"D().hello() → {D().hello()}")
    print(f"D.__mro__   → {[c.__name__ for c in D.__mro__]}")
    # super داخل الوراثة المتعددة يتبع MRO وليس الأب المباشر فقط!


# ============================================================================
# Part 3: Composition vs Inheritance
# ============================================================================
class Engine:
    """مكوّن مستقل — Engine لا IS-A Car بل جزء منه."""

    def __init__(self, horsepower: int):
        self.horsepower = horsepower

    def start(self) -> str:
        return f"Engine rumbling ({self.horsepower}hp)"


class Car:
    """Composition (has-a): Car يحتوي Engine. نمرر الطلبات (delegation)."""

    def __init__(self, model: str, horsepower: int):
        self.model = model
        self.engine = Engine(horsepower)   # ✅ contains, not inherits

    def start(self) -> str:
        return f"[{self.model}] " + self.engine.start()

    @property
    def horsepower(self) -> int:
        return self.engine.horsepower


class SportsCar(Car):
    """هنا وراثة مشروعة: SportsCar IS-A Car فعلًا."""

    def __init__(self, model: str, horsepower: int, turbo: bool = True):
        super().__init__(model, horsepower)
        self.turbo = turbo

    def start(self) -> str:
        base = super().start()             # نستفيد من الأب
        return base + (" + TURBO!" if self.turbo else "")


def demo_composition() -> None:
    print("\n=== Composition vs Inheritance ===")
    car = Car("Sedan", 150)
    print(car.start())
    print(f"car.horsepower (delegated) → {car.horsepower}")

    sport = SportsCar("GT", 400)
    print(sport.start())
    print(f"SportsCar MRO → {[c.__name__ for c in SportsCar.__mro__]}")
    # التركيب يعطي flexibility: بدّل Engine بـ ElectricEngine بدون لمس Car


def main() -> None:
    print("######## 03 - INHERITANCE & COMPOSITION ########\n")
    demo_inheritance()
    demo_mro()
    demo_composition()
    print("\n✅ is-a → inheritance | has-a → composition. غالبًا Composition!")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) أضف كلاس Bird(Animal) فيه speak() و fly()، ثم أنشئ قائمة حيوانات
#    واطبع describe() لكلها، و Bird منها فقط من يستطع الطيران (isinstance).
#
# 2) اكسر الـ MRO عمدًا: اكتب class Bad(B, A) بدل D ولاحظ ماذا يحدث
#    عند استدعاء Bad().hello() — لماذا؟ (اقرأ عن cooperative super).
#
# 3) حوّل Car إلى composition أعمق: Car يحتوي Engine و Wheels (قائمة
#    4 كائنات Wheel) واطبع حالة السيارة كلها.
#
# 4) اكتب class LoggingAnimal يلف describe() بـ print للـ input/output
#    باستخدام الوراثة (override + super().describe()).
#
# 5) تفكير: لماذا يفضّل معظم مكتبي PyTorch و Hugging Face التركيب
#    (model يحتوي layers) بدل وراثة عميقة؟ اكتب سببين.
# ============================================================================

if __name__ == "__main__":
    main()
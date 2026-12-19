# ============================================================================
# 01 - OOP: Classes & Objects  (الكلاسات والكائنات)
# ============================================================================
# الدرس الأول: في بايثون كل شيء كائن (object)، والكلاس هو "مخطط" يصنع الكائنات.
# الكائن = بيانات (attributes) + سلوك (methods). نستخدم OOP لأن كود LLMs مثل
# PyTorch مبني على كلاسات: Model، Layer، Optimizer... فأتقن هذا الدرس جيدًا.
# ============================================================================

class Dog:
    """A simple dog class: attributes + methods."""

    # class attribute: مشترك بين كل الكلاب (shared by ALL instances)
    # سمة الكلاس = عداد أو قيمة ثابتة لكل الكائنات
    count = 0

    def __init__(self, name: str, age: int):
        """Constructor: runs once when you call Dog(...).
        `self` هو الكائن نفسه الذي أنشأه بايثون (self = this في لغات أخرى)."""
        self.name = name      # instance attributes: لكل كائن نسخة خاصة
        self.age = age
        Dog.count += 1        # كل كائن جديد يزيد العداد

    def bark(self) -> str:
        """Instance method: أول معامل دائمًا self."""
        return f"{self.name} says: Woof! (age {self.age})"

    def birthday(self) -> None:
        """Method that MUTATES state — هذا الفرق بين السمة والكلاس."""
        self.age += 1

    @classmethod
    def total(cls) -> int:
        """Class method: يأخذ cls (الكلاس نفسه) بدل self.
        مفيد لعمل alternative constructors مثل Dog.from_string()."""
        return cls.count

    @staticmethod
    def dog_years(age: int) -> float:
        """Static method: لا يأخذ self ولا cls — مجرد دالة داخل الكلاس."""
        return round(age * 7, 1)


def demo_attributes() -> None:
    """Class vs instance attributes — الفرق الجوهري."""
    print("=== Class vs Instance attributes ===")
    rex = Dog("Rex", 3)
    luna = Dog("Luna", 5)

    print(rex.bark())
    print(luna.bark())
    print(f"Dogs created so far: {Dog.count}")   # أو Dog.total()

    rex.birthday()
    print(f"Rex after birthday: {rex.age}")      # 4 — سمة instance تغيّرت
    print(f"Luna age unchanged: {luna.age}")     # 5 — كل كائن مستقل

    # ⚠️ فخ شهير: لو كتبت Dog.count = 10 بدل self.count = ...
    # فستكتب على الكلاس لا على الكائن!
    rex.nickname = "Ricky"   # إضافة سمة جديدة لكائن واحد فقط
    print(f"New instance attribute: {rex.nickname}")


def demo_properties() -> None:
    """Properties: getattr/setattr بدون دالة — حماية البيانات."""
    print("\n=== Properties ===")

    class BankAccount:
        def __init__(self, owner: str, balance: float):
            self.owner = owner
            self._balance = balance   # underscore = "خاصة" (اتفاق، ليس إجبار)

        @property
        def balance(self) -> float:
            """Getter: يُستدعى بدون أقواس → account.balance"""
            return self._balance

        @balance.setter
        def balance(self, amount: float) -> None:
            """Setter: هنا نضع التحقق (validation) — فائدة الـ property."""
            if amount < 0:
                raise ValueError("Balance cannot be negative!")
            self._balance = amount

        @property
        def summary(self) -> str:
            """Read-only computed property (لا يوجد setter)."""
            return f"{self.owner}: ${self.balance:.2f}"

    acc = BankAccount("Sara", 100)
    print(acc.summary)          # property بدون ()
    acc.balance = 250           # يستدعي الـ setter
    print(acc.summary)
    try:
        acc.balance = -5         # يستدعي الـ setter → raise
    except ValueError as e:
        print(f"Validation caught it: {e}")


def main() -> None:
    print("################ 01 - OOP CLASSES ################\n")

    # إنشاء الكائن: Dog("Rex", 3) يستدعي __init__ تلقائيًا
    dog = Dog("Rex", 3)
    print(f"type(dog) = {type(dog)}")
    print(f"dog.name  = {dog.name}")
    print(f"dir has __init__? {'__init__' in dir(Dog)}")
    print(dog.bark())
    print(f"Static: 2 dog years = {Dog.dog_years(2)}")
    print()

    demo_attributes()
    print()
    demo_properties()

    print("\n✅ Done. OOP = blueprint (class) + house (instance).")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب كلاس `Rectangle(width, height)` مع methods:
#    area() و perimeter() و property اسمه is_square يرجع True إذا تساوى
#    الضلعان. جرّبه في main().
#
# 2) أضف إلى كلاس Dog عدّاد class attribute آخر اسمه `names` (list).
#    اجعل __init__ يضيف الاسم لكل الكلاب، و classmethod باسم roster()
#    يطبع كل أسماء الكلاب حتى الآن.
#
# 3) الفخ: عدّل BankAccount بحيث يكون nickname اختياريًا في __init__
#    بقيمة افتراضية، ثم أنشئ 3 حسابات واطبع report لكل حساب.
#
# 4) فكّر: ماذا يطبع `luna.nickname` لو عرّفت nickname على rex فقط؟
#    (إجابة: AttributeError — جرّبها وتأكد، ثم اقرأ عن getattr).
# ============================================================================

if __name__ == "__main__":
    main()
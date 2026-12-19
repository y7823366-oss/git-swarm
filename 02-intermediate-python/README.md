# Module 02 — Intermediate Python (بايثون المتوسطة)

> **Module 02 of the course: Python from Zero → Building LLMs**
> بعد إتمام Module 01 (الأساسيات: متغيرات، شروط، حلقات، دوال، قوائم) نحول بايثون من "سكربتات" إلى **لغة هندسة برمجيات حقيقية**: OOP، generators، decorators، ملفات، async، واختبارات.

---

## 🎯 ماذا تتعلم في هذا الموديول؟

| # | الملف | الموضوع |
|---|-------|---------|
| 01 | `01_oop_classes.py` | الكلاسات، `__init__`، methods، class vs instance، properties |
| 02 | `02_dataclasses_and_dunders.py` | `@dataclass` والدوال السحرية `__repr__ / __str__ / __eq__ / __len__` |
| 03 | `03_inheritance_composition.py` | الوراثة، `super`، MRO، التركيب مقابل الوراثة |
| 04 | `04_modules_and_packages.py` | آلية الـ import، `__name__`، الحزم، مكتبات stdlib المفيدة |
| 05 | `05_file_io.py` | الملفات، `pathlib`، قراءة/كتابة txt و JSON و CSV |
| 06 | `06_iterators_generators.py` | بروتوكول الـ iterator، `yield`، `itertools` |
| 07 | `07_decorators.py` | closures، كتابة decorators، `@functools.wraps`، التراكب |
| 08 | `08_context_managers.py` | `with`، `__enter__/__exit__`، `contextlib` |
| 09 | `09_type_hints.py` | Type hints، `typing`، Generics، أداة mypy |
| 10 | `10_asyncio_intro.py` | `async/await`، Tasks، `gather` — أساس استخدام المكتبات لاحقًا |
| 11 | `11_testing_pytest.py` | درس: كيف تكتب اختبارات بـ pytest |
| 12 | `12_tests_example.py` | تطبيق عملي: اختبارات حقيقية تمشي مع `pytest` |
| 13 | `13_mini_project.py` | 🏆 مشروع ختامي: Task Manager (OOP + JSON + error handling) |

---

## 📚 ترتيب الدراسة

```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 → 13
```

- **01–03**: كائنات و OOP (قلب الموديول — لا تتخطَّها).
- **04–05**: تنظيم الكود والملفات.
- **06–08**: ثلاثي مهم جدًا (iterators / decorators / context managers) — هذه أدوات المكتبات الكبرى مثل PyTorch.
- **09–10**: type hints و async.
- **11–13**: اختبارات + المشروع الختامي.

---

## ▶️ طريقة التشغيل

كل ملف درس **standalone** — شغّله مباشرة:

```bash
python 01_oop_classes.py
python 07_decorators.py
```

لا حاجة لتثبيت أي شيء: **stdlib فقط**. استثناء واحد: ملف الاختبار `12_tests_example.py` يحتاج pytest:

```bash
pip install pytest
pytest 12_tests_example.py -v
```

---

## ✅ المتطلبات السابقة

- **Module 01 مكتمل**: متغيرات، أنواع البيانات، الشروط، الحلقات، الدوال، `list/dict/set/tuple`، الفهارس والشرائح.
- تثبيت Python 3.10+ على جهازك.
- محرر (VS Code موصى به) + terminal.

---

## 🧪 نصيحة الدراسة

1. اقرأ الدرس، **ثم شغّله وشاهد الـ output**.
2. عدّل الكود و اكسر عمده عن قصد — اقرأ رسالة الخطأ.
3. حل تمارين 🏋️ EXERCISES في نهاية كل ملف قبل الانتقال للتالي.
4. المشروع الختامي (13) يجمع كل شيء — لا تبدأه قبل الدرس 12.

---

## 🔗 English Summary

Module 02 takes you from beginner scripts to real Python engineering:
OOP, dataclasses, inheritance, modules, file I/O, iterators & generators,
decorators, context managers, type hints, asyncio basics, pytest, and a
capstone Task Manager project. Prerequisite: Module 01 completed.
Every lesson file runs standalone with `python <file>.py` (stdlib only,
except the pytest test file). Study the files in numerical order.
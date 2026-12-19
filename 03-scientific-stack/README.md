# Module 03 — Scientific Python Stack

## 🇸🇦 نظرة عامة (بالعربية)

هذا هو **العمود الفقري** لكل ما ستبنيه بعد ذلك في الدورة: مكتبات **NumPy** و**Pandas** و**Matplotlib** و**scikit-learn** هي نفس الأدوات التي تعمل خلف الكواليس في PyTorch وTransformers وتحليل بيانات النماذج اللغوية. حتى لو لم تستخدمها مباشرة يومياً داخل LLM، فكل أوزان النماذج هي مصفوفات NumPy، وكل training pipeline تقريباً يبني عليها.

### الترتيب المقترح للدراسة

| # | الملف | الموضوع |
|---|-------|---------|
| 1 | `numpy/01_basics.py` | المصفوفات، الـ dtype، الشكل، الفهرسة والشرائط المنطقية |
| 2 | `numpy/02_operations.py` | المتجهات، Broadcasting، الدوال العامة، العشوائية |
| 3 | `numpy/03_linalg.py` | ضرب المصفوفات، المعكوس، القيم الذاتية — **رياضيات الـ LLMs** |
| 4 | `pandas/01_series_dataframe.py` | Series وDataFrame والفهرسة وloc/iloc |
| 5 | `pandas/02_filtering_sorting.py` | الفلترة، query، الترتيب، apply/map |
| 6 | `pandas/03_groupby_aggregation.py` | groupby، agg، transform، pivot_table |
| 7 | `pandas/04_cleaning.py` | البيانات المفقودة، التكرار، الدمج، التنظيف |
| 8 | `pandas/05_io.py` | قراءة/كتابة CSV وJSON وتوليد بيانات فوضوية وتنظيفها |
| 9 | `matplotlib/01_plotting.py` | الخطوط والأعمدة والتشتت والمدرجات والـ subplots |
| 10 | `sklearn/01_first_model.py` | أول نموذج: train/test split، انحدار وتصنيف، المقاييس |
| 11 | `mini_project_data_analysis.py` | مشروع مصغّر كامل من التوليد إلى التقرير |

### التثبيت

```bash
pip install numpy pandas matplotlib scikit-learn
```

كل درس مستقل وقابل للتشغيل مباشرة:

```bash
python numpy/01_basics.py
```

جميع الملفات **تولّد بياناتها اصطناعياً** (لا حاجة لأي تحميل)، وملفات matplotlib تحفظ صور PNG بدل فتح نافذة.

### لماذا هذا مهم للـ LLMs؟ (Modules 04–06)

- أوزان النموذج = مصفوفات **NumPy** ضخمة.
- توكنات النص تتحول إلى IDs ثم embeddings = **جداول Pandas/NumPy**.
- تقييم النماذج (loss curves، attention maps) = **Matplotlib**.
- أول experiments على البيانات (tokenizers، datasets) = **Pandas + sklearn**.

## 🇬🇧 English Summary

The scientific Python stack you will reuse everywhere in modules 04–06. NumPy arrays are the math engine of every neural network, Pandas handles datasets and token tables, Matplotlib visualizes training, and scikit-learn gives you your first end-to-end ML pipeline. Each lesson runs standalone (`python file.py`), generates synthetic data with `numpy.random`, and saves PNGs instead of blocking windows.

**Install:** `pip install numpy pandas matplotlib scikit-learn`

**Study order:** numpy basics → operations → linalg, then pandas series/dataframes → filtering → groupby → cleaning → I/O, then matplotlib, sklearn, and finally the mini project.

🏋️ Finish `mini_project_data_analysis.py` (including its exercises) before moving to Module 04 — it is the bridge.
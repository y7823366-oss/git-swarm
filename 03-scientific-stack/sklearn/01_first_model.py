# ============================================================
# SKLEARN 01 — أول نموذج تعلّم آلة لك
# ============================================================
# scikit-learn هي البوابة إلى ML: API موحّد لكل النماذج
# (fit/predict/transform). هنا: train/test split، انحدار خطي،
# تصنيف لوجستي، Pipeline، ومقاييس Accuracy وConfusion Matrix.
# البيانات تولّيدية (numpy) — لا تحتاج أي تنزيل.
# شغّله بـ:  python sklearn/01_first_model.py
# ============================================================
"""
scikit-learn — your first models.

THE SKLEARN API CONTRACT (memorize this — it's everywhere):
    model.fit(X_train, y_train)     # learn
    model.predict(X_test)           # infer
    model.score(X_test, y_test)     # default metric

The same fit/predict shape appears in PyTorch training loops,
HuggingFace, and every ML library you'll meet in modules 04-06.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}")


def make_regression_data(n: int = 500, seed: int = 42):
    """بيانات انحدار:_house price = w·features + noise.

    نولّد y من خط مستقيم + ضوضاء، ثم نطلب من النموذج
    أن يستخرج الأوزان w مرة أخرى من البيانات وحدها.
    """
    rng = np.random.default_rng(seed)
    area = rng.uniform(40, 200, n)          # m²
    rooms = rng.integers(1, 6, n)
    age = rng.integers(0, 30, n)
    price = 50 * area + 20_000 * rooms - 800 * age + rng.normal(0, 8_000, n)
    X = pd.DataFrame({"area": area, "rooms": rooms, "age": age})
    y = price
    return X, y


def make_classification_data(n: int = 500, seed: int = 42):
    """بيانات تصنيف: spam / not-spam من ميزتين عدديتين."""
    rng = np.random.default_rng(seed)
    links = np.concatenate([rng.normal(1, 1, n // 2), rng.normal(6, 2, n // 2)])
    caps = np.concatenate([rng.normal(0.1, 0.1, n // 2), rng.normal(0.7, 0.2, n // 2)])
    X = pd.DataFrame({"links": np.abs(links), "caps_ratio": np.clip(caps, 0, 1)})
    y = (links > 3.5).astype(int)           # 0=ham, 1=spam
    return X, y


def regression_demo() -> None:
    section("1) LINEAR REGRESSION — LinearRegression")
    X, y = make_regression_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # مقارنة الأوزان المستخرجة بالقيم الحقيقية التي تولّدنا بها البيانات:
    print(f"true weights ~ area=50000/room=20000/age=-800 (scaled by units)")
    for name, w in zip(X.columns, model.coef_):
        print(f"  learned coef[{name:>5}] = {w:,.0f}")
    print(f"  intercept = {model.intercept_:,.0f}")

    print(f"\nMAE  = {mean_absolute_error(y_test, y_pred):,.0f}")
    print(f"RMSE = {np.sqrt(mean_squared_error(y_test, y_pred)):,.0f}")
    print(f"R²   = {r2_score(y_test, y_pred):.3f}   (1.0 = مثالي)")


def classification_demo() -> None:
    section("2) LOGISTIC REGRESSION — Pipeline + Scaler")
    X, y = make_classification_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )

    # Pipeline: خط أنابيب واحد — تقييس ثم تصنيف.
    # هذا النمط (Pipeline) هو نفس فلسفة الـ layers في الشبكات العصبية.
    model = Pipeline([
        ("scaler", StandardScaler()),          # وحّد المقاييس
        ("clf", LogisticRegression()),         # ثم صنّف
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"accuracy = {acc:.3f}")

    print("\nConfusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

    # احتمال بدل قرار فقط — predict_proba:
    proba = model.predict_proba(X_test)[:5, 1]
    print("\nfirst 5 spam probabilities:", np.round(proba, 3))


# ============================================================
# 🏋️ EXERCISES
# ============================================================
# 1. في regression_demo: غيّر seed في make_regression_data ولاحظ
#    تذبذب الأوزان المستخرجة. لماذا؟
# 2. استبدل test_size=0.2 بـ 0.5 و0.8 — كيف يتأثر R²؟ ولماذا؟
# 3. أضف ميزة رابعة (مثلاً "floor") للبيانات ودرّب من جديد.
# 4. في التصنيف: جرّب LogisticRegression(C=0.01) و(C=100) —
#    ماذا يفعل C؟ (تلميح: هو مقلوب قوة الـ regularization)
# 5. متقدم: استخدم KNeighborsClassifier من sklearn وقارن
#    الـ accuracy معه داخل نفس الـ Pipeline.
# ============================================================


def main() -> None:
    regression_demo()
    classification_demo()
    print(f"\n✅ done — نفس الـ fit/predict API الذي تراه في كل ML libraries.")


if __name__ == "__main__":
    main()
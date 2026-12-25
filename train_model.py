# train_model.py – МОДЕЛЬ: чи буде рядок замовлення збитковим (прибуток < 0).
# Спершу:  python prepare.py      Запуск:  python train_model.py
# Дані беремо з бази, навчену модель зберігаємо у файл, api.py її лише читає.
import logging
import sqlite3
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare import BASE_DIR, DB_FILE, LOG_FILE, LOG_FORMAT

MODEL_FILE = BASE_DIR / "model" / "loss_model.joblib"
TEXT_COLUMNS = ["category", "sub_category"]
NUMBER_COLUMNS = ["sales", "discount"]
FEATURES = TEXT_COLUMNS + NUMBER_COLUMNS       # за чим передбачаємо
THRESHOLD = 0.5                                # ймовірність збитку від 50 % -> попереджаємо

log = logging.getLogger("model")


def main():
    # 1. ДАНІ З БАЗИ. Лише Kaggle: замовлення користувача можуть бути без прибутку
    if not DB_FILE.exists():
        log.error("Немає бази %s", DB_FILE.name)
        print("Базу не створено. Спершу запустіть: python prepare.py")
        sys.exit(1)
    db = sqlite3.connect(DB_FILE)
    try:
        df = pd.read_sql("SELECT category, sub_category, sales, discount, profit "
                         "FROM orders WHERE source = 'kaggle'", db)
    finally:
        db.close()

    # 2. ЩО ЗА ЧИМ ПЕРЕДБАЧАЄМО
    X = df[FEATURES]                           # прибутку тут немає: до продажу ТП його не знає
    y = (df["profit"] < 0).astype(int)         # 1 – збиток, 0 – ні

    # 3. ДІЛИМО: на 80 % модель вчиться, 20 % ховаємо для чесної перевірки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # 4. ОБРОБКА + МОДЕЛЬ одним конвеєром. Текст модель не розуміє -> колонки з 0 і 1
    encoder = ColumnTransformer(
        [("text", OneHotEncoder(handle_unknown="ignore"), TEXT_COLUMNS)],
        remainder="passthrough",               # числа лишаємо як є
    )
    model = Pipeline([
        ("encoder", encoder),
        ("forest", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                          class_weight="balanced", random_state=42)),
    ])
    model.fit(X_train, y_train)                # навчання – лише на train

    # 5. ПЕРЕВІРКА на рядках, яких модель не бачила. [:, 1] – ймовірність класу 1 (збиток)
    p_loss = model.predict_proba(X_test)[:, 1]
    warned = (p_loss >= THRESHOLD).astype(int)
    metrics = {
        "recall": round(float(recall_score(y_test, warned)), 3),        # яку частку збитків упіймали
        "precision": round(float(precision_score(y_test, warned)), 3),  # яка частка попереджень слушна
        "roc_auc": round(float(roc_auc_score(y_test, p_loss)), 3),
    }
    # для порівняння: просте правило без моделі «знижка від 30 % – це збиток»
    rule = (X_test["discount"] >= 0.3).astype(int)
    rule_recall = round(float(recall_score(y_test, rule)), 3)
    rule_precision = round(float(precision_score(y_test, rule)), 3)

    # 6. ЗБЕРІГАЄМО модель разом з порогом і метриками
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": THRESHOLD, "metrics": metrics}, MODEL_FILE)
    log.info("Модель навчено на %s рядках, перевірено на %s: %s", len(X_train), len(X_test), metrics)

    print(f"Збиткових рядків у даних: {y.mean():.1%}")
    print(f"Модель:  упіймала {metrics['recall']:.1%} збитків, слушних попереджень {metrics['precision']:.1%}")
    print(f"Правило: упіймало {rule_recall:.1%} збитків, слушних попереджень {rule_precision:.1%}")
    print(f"ROC AUC моделі: {metrics['roc_auc']}. Збережено: {MODEL_FILE.name}")


if __name__ == "__main__":
    logging.basicConfig(filename=LOG_FILE, encoding="utf-8", level=logging.INFO, format=LOG_FORMAT)
    main()

# prepare.py – ПІДГОТОВКА ДАНИХ: CSV з Kaggle -> чистка в pandas -> база SQLite.
# Запуск з кореня проєкту:  python prepare.py
# Кожен крок пише в app.log, скільки рядків прибрав.
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "data" / "Sample - Superstore.csv"
DB_FILE = BASE_DIR / "db" / "superstore.db"
LOG_FILE = BASE_DIR / "app.log"

LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
log = logging.getLogger("prepare")

# Структура бази: 2 таблиці. orders – рядки замовлень, customers – довідник клієнтів.
SCHEMA = """
CREATE TABLE customers (
    customer_id   TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment       TEXT NOT NULL
);

CREATE TABLE orders (
    row_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id      TEXT NOT NULL,
    order_date    TEXT NOT NULL,                 -- 'РРРР-ММ-ДД'
    ship_date     TEXT,
    ship_mode     TEXT,
    customer_id   TEXT NOT NULL,
    city          TEXT,
    state         TEXT,
    postal_code   TEXT,
    region        TEXT NOT NULL,
    product_id    TEXT,
    category      TEXT NOT NULL,
    sub_category  TEXT NOT NULL,
    product_name  TEXT,
    sales         REAL NOT NULL CHECK (sales > 0),
    quantity      INTEGER NOT NULL CHECK (quantity > 0),
    discount      REAL NOT NULL CHECK (discount BETWEEN 0 AND 1),
    profit        REAL,                          -- у записів користувача може бути порожнім
    order_month   TEXT NOT NULL,                 -- нова колонка: 'РРРР-ММ'
    discount_band TEXT NOT NULL,                 -- нова колонка: рівень знижки
    margin_pct    REAL,                          -- нова колонка: прибуток / продажі, %
    source        TEXT NOT NULL DEFAULT 'kaggle',-- 'kaggle' або 'user'
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);
"""


def discount_band(discount):
    """Рівень знижки для аналітики: 0 -> «без знижки», до 0.2 -> «до 20 %», ..."""
    if discount == 0:
        return "без знижки"
    elif discount <= 0.2:                     # знижка – частка від 1: 0.2 = 20 %
        return "до 20 %"
    elif discount <= 0.4:
        return "21–40 %"
    else:
        return "понад 40 %"


def drop_and_log(df, bad, what):
    """Прибирає рядки, де bad == True, і пише в лог, скільки прибрано."""
    removed = int(bad.sum())
    log.info("%s: прибрано %s рядків", what, removed)
    return df[~bad]


def main():
    # 1. ФАЙЛ. Немає CSV -> зрозуміле повідомлення, а не traceback
    if not CSV_FILE.exists():
        log.error("Немає файла %s", CSV_FILE)
        print(f"Не знайдено {CSV_FILE.name}. Скачайте датасет Superstore з Kaggle і покладіть у папку data/.")
        sys.exit(1)

    df = pd.read_csv(CSV_FILE, encoding="latin-1")       # файл не в UTF-8: є символи на кшталт «ö»
    log.info("Прочитано рядків: %s, колонок: %s", len(df), len(df.columns))

    # 2. НАЗВИ КОЛОНОК: "Sub-Category" -> "sub_category"
    df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace("-", "_")

    # 3. ТИПИ: дати з тексту 'М/Д/РРРР', числа з тексту; що не перетворилось -> пропуск
    # у CSV дата виглядає як 11/8/2016: %m – місяць, %d – день, %Y – рік із 4 цифр
    df["order_date"] = pd.to_datetime(df["order_date"], format="%m/%d/%Y", errors="coerce")
    df["ship_date"] = pd.to_datetime(df["ship_date"], format="%m/%d/%Y", errors="coerce")
    for column in ["sales", "quantity", "discount", "profit"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # 4. ПРОПУСКИ в обов'язкових колонках
    required = ["order_date", "customer_id", "sales", "quantity", "discount"]
    df = drop_and_log(df, df[required].isna().any(axis=1), "Пропуски")

    # 5. НЕМОЖЛИВІ ЗНАЧЕННЯ
    impossible = (df["sales"] <= 0) | (df["quantity"] <= 0) | (df["discount"] < 0) | (df["discount"] > 1)
    df = drop_and_log(df, impossible, "Неможливі значення")

    # 6. ДУБЛІКАТИ: row_id різний у кожного рядка, тому порівнюємо без нього
    df = drop_and_log(df, df.drop(columns="row_id").duplicated(), "Дублікати")

    # 7. ЗАЙВЕ І ФОРМАТ: країна в усіх рядках одна; індекс читався як число й загубив нулі
    log.info("Колонка country має одне значення (%s) – прибираємо", df["country"].iloc[0])
    df = df.drop(columns="country")
    df["postal_code"] = df["postal_code"].astype(str).str.zfill(5)   # 1040 -> '01040': в індексі США 5 цифр

    # 8. НОВІ КОЛОНКИ
    df["order_month"] = df["order_date"].dt.strftime("%Y-%m")
    df["discount_band"] = df["discount"].apply(discount_band)
    # маржа = прибуток / продажі * 100
    df["margin_pct"] = (df["profit"] / df["sales"] * 100).round(1)
    df["source"] = "kaggle"

    # у SQLite дата – це текст 'РРРР-ММ-ДД'
    df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")
    df["ship_date"] = df["ship_date"].dt.strftime("%Y-%m-%d")

    # 9. ДВІ ТАБЛИЦІ: клієнт записаний один раз, у замовленнях лишається лише його id
    customers = df[["customer_id", "customer_name", "segment"]].drop_duplicates("customer_id")
    orders = df.drop(columns=["customer_name", "segment"])

    # 10. БАЗА: щоразу будуємо з нуля
    DB_FILE.parent.mkdir(exist_ok=True)
    try:
        DB_FILE.unlink(missing_ok=True)
    except PermissionError:
        # Windows не дає видалити файл, поки базу відкрито (вікно Interactive, DB Browser, API)
        log.error("Базу %s відкрито в іншій програмі – не можу перебудувати", DB_FILE.name)
        print("Базу відкрито в іншій програмі. Закрийте її (вікно Interactive – Restart, API – Ctrl+C) і запустіть ще раз.")
        sys.exit(1)
    conn = sqlite3.connect(DB_FILE)
    try:
        conn.executescript(SCHEMA)
        customers.to_sql("customers", conn, if_exists="append", index=False)
        orders.to_sql("orders", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()

    log.info("База готова: %s клієнтів, %s рядків замовлень", len(customers), len(orders))
    print(f"Готово: {DB_FILE.name} – {len(customers)} клієнтів, {len(orders)} рядків замовлень. Подробиці в app.log")


# Лог налаштовуємо лише тоді, коли файл ЗАПУСКАЮТЬ (python prepare.py).
# api.py робить import prepare, щоб узяти DB_FILE і discount_band, – і тоді цей блок не виконується.
if __name__ == "__main__":
    logging.basicConfig(filename=LOG_FILE, encoding="utf-8", level=logging.INFO, format=LOG_FORMAT)
    main()

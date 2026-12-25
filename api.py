# api.py – API на FastAPI: замовлення Superstore і відповіді на 5 питань до даних.
# Спершу:  python prepare.py      Запуск:  python -m fastapi dev api.py   ->  http://127.0.0.1:8000/docs
import logging
import sqlite3
import time

import joblib
import pandas as pd

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from models import Customer, LossIn, LossOut, Order, OrderIn
from prepare import DB_FILE, LOG_FILE, LOG_FORMAT, discount_band
from train_model import FEATURES, MODEL_FILE

# ---------- ЛОГУВАННЯ: термінал + той самий app.log, що й у prepare.py ----------
console = logging.StreamHandler()
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
# чужі бібліотеки – лише WARNING і вище, наш логер "api" – з INFO
logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT, handlers=[console, file_handler])
log = logging.getLogger("api")
log.setLevel(logging.INFO)

api = FastAPI(
    title="Асистент торгового представника – Superstore API",
    version="1.0",
    description="Замовлення з датасету Superstore (Kaggle) і аналітика для торгового представника.",
)


class DatabaseMissing(Exception):
    """Бази немає: забули запустити prepare.py."""


class ModelMissing(Exception):
    """Файла моделі немає: забули запустити train_model.py."""


# ---------- З'ЄДНАННЯ З БАЗОЮ: нове на кожен запит ----------
def get_db():
    if not DB_FILE.exists():
        # без цієї перевірки sqlite3.connect мовчки створив би нову порожню базу
        raise DatabaseMissing()
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row            # row["sales"] замість row[0]
    try:
        yield conn
    finally:
        conn.close()


def as_dicts(rows):
    """Рядки з бази -> список словників (FastAPI віддає їх як JSON)."""
    return [dict(r) for r in rows]


# Один SELECT для списку й для одного замовлення: замовлення + ім'я клієнта
ORDER_SELECT = """
    SELECT o.row_id, o.order_id, o.order_date, o.customer_id, c.customer_name,
           o.region, o.category, o.sub_category, o.sales, o.quantity, o.discount,
           o.profit, o.discount_band, o.margin_pct, o.source
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
"""


def find_order(db, row_id):
    """Одне замовлення. Немає -> 404."""
    row = db.execute(ORDER_SELECT + " WHERE o.row_id = ?", (row_id,)).fetchone()
    if row is None:
        log.warning("Замовлення %s не знайдено", row_id)
        raise HTTPException(status_code=404, detail="Замовлення не знайдено")
    return Order(**dict(row))


# ---------- ЛОГ КОЖНОГО ЗАПИТУ І ОБРОБКА ПОМИЛОК ----------
@api.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


@api.exception_handler(DatabaseMissing)
async def database_missing(request: Request, exc: DatabaseMissing):
    log.error("Немає бази %s", DB_FILE)
    # 503 – сервіс тимчасово недоступний: API працює, але без даних
    return JSONResponse(status_code=503, content={"detail": "Базу не створено: запустіть python prepare.py"})


@api.exception_handler(ModelMissing)
async def model_missing(request: Request, exc: ModelMissing):
    log.error("Немає моделі %s", MODEL_FILE)
    return JSONResponse(status_code=503, content={"detail": "Модель не навчено: запустіть python train_model.py"})


@api.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    log.exception("Помилка під час %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Внутрішня помилка сервера"})


# ---------- СЛУЖБОВЕ ----------
@api.get("/api/health", tags=["службове"], summary="Чи працює API")
def health():
    return {"status": "ok"}


# ---------- ДОВІДНИК КЛІЄНТІВ ----------
@api.get("/api/customers", tags=["клієнти"], summary="Список клієнтів")
def list_customers(db: sqlite3.Connection = Depends(get_db)) -> list[Customer]:
    rows = db.execute("SELECT * FROM customers ORDER BY customer_name").fetchall()
    return [Customer(**dict(r)) for r in rows]


# ---------- ЗАМОВЛЕННЯ ----------
@api.get("/api/orders", tags=["замовлення"], summary="Замовлення з фільтрами")
def list_orders(
    region: str | None = Query(default=None, description="Central, East, South, West"),
    category: str | None = Query(default=None, description="Furniture, Office Supplies, Technology"),
    source: str | None = Query(default=None, description="kaggle або user"),
    limit: int = Query(default=50, ge=1, le=500, description="Скільки рядків: 1…500"),
    db: sqlite3.Connection = Depends(get_db),
) -> list[Order]:
    # (? IS NULL OR ...) – фільтр не заданий -> умова істинна для всіх рядків
    rows = db.execute(
        ORDER_SELECT + """
        WHERE (? IS NULL OR o.region = ?)
          AND (? IS NULL OR o.category = ?)
          AND (? IS NULL OR o.source = ?)
        ORDER BY o.order_date DESC, o.row_id DESC
        LIMIT ?""",
        (region, region, category, category, source, source, limit),
    ).fetchall()
    if not rows:
        log.info("Фільтр без результатів: region=%s, category=%s, source=%s", region, category, source)
    return [Order(**dict(r)) for r in rows]


@api.get("/api/orders/{row_id}", tags=["замовлення"], summary="Одне замовлення")
def get_order(row_id: int, db: sqlite3.Connection = Depends(get_db)) -> Order:
    return find_order(db, row_id)


@api.post("/api/orders", status_code=201, tags=["замовлення"], summary="Додати замовлення")
def create_order(data: OrderIn, db: sqlite3.Connection = Depends(get_db)) -> Order:
    customer = db.execute(
        "SELECT customer_id FROM customers WHERE customer_id = ?", (data.customer_id,)
    ).fetchone()
    if customer is None:
        log.warning("Замовлення для невідомого клієнта %s", data.customer_id)
        raise HTTPException(status_code=404, detail="Клієнта не знайдено")

    # ті самі нові колонки, що й у prepare.py, – тому запис одразу видно в аналітиці
    margin = round(data.profit / data.sales * 100, 1) if data.profit is not None else None
    # Номер = майбутній row_id. AUTOINCREMENT ніколи не видає номер повторно, навіть після DELETE;
    # останній виданий номер SQLite тримає у службовій таблиці sqlite_sequence.
    # (COUNT(*) + 1 не годиться: після DELETE номер повторився б.)
    last_id = db.execute("SELECT seq FROM sqlite_sequence WHERE name = 'orders'").fetchone()[0]
    order_id = f"USR-{last_id + 1}"                          # USR-9995, USR-9996, ...

    cur = db.execute(
        """INSERT INTO orders (order_id, order_date, customer_id, region, category, sub_category,
                               sales, quantity, discount, profit,
                               order_month, discount_band, margin_pct, source)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'user')""",
        (
            order_id, data.order_date.isoformat(), data.customer_id, data.region, data.category,
            data.sub_category, data.sales, data.quantity, data.discount, data.profit,
            data.order_date.strftime("%Y-%m"), discount_band(data.discount), margin,
        ),
    )
    db.commit()
    log.info("Додано замовлення %s (%s) для %s на %s", order_id, cur.lastrowid, data.customer_id, data.sales)
    return find_order(db, cur.lastrowid)


@api.delete("/api/orders/{row_id}", status_code=204, tags=["замовлення"], summary="Видалити своє замовлення")
def delete_order(row_id: int, db: sqlite3.Connection = Depends(get_db)) -> None:
    order = find_order(db, row_id)
    if order.source != "user":
        # дані Kaggle – історія, їх не видаляємо; лише те, що додали через застосунок
        log.warning("Спроба видалити замовлення Kaggle %s", row_id)
        raise HTTPException(status_code=403, detail="Можна видаляти лише замовлення, додані через застосунок")
    db.execute("DELETE FROM orders WHERE row_id = ?", (row_id,))
    db.commit()
    log.info("Видалено замовлення %s (%s)", order.order_id, row_id)


# ---------- АНАЛІТИКА: 5 питань до даних (ті самі запити, що в explore.py) ----------
@api.get("/api/stats/discounts", tags=["аналітика"], summary="1. Чи окупаються знижки")
def stats_discounts(db: sqlite3.Connection = Depends(get_db)) -> list[dict]:
    rows = db.execute("""
        SELECT discount_band,
               COUNT(*)                                    AS rows_count,
               ROUND(SUM(sales))                           AS sales,
               ROUND(SUM(profit))                          AS profit,
               ROUND(SUM(profit) * 100.0 / SUM(sales), 1)  AS margin_pct
        FROM orders
        GROUP BY discount_band
        ORDER BY margin_pct DESC
    """).fetchall()
    return as_dicts(rows)


@api.get("/api/stats/loss-subcategories", tags=["аналітика"], summary="2. Збиткові підкатегорії")
def stats_loss_subcategories(db: sqlite3.Connection = Depends(get_db)) -> list[dict]:
    rows = db.execute("""
        SELECT sub_category, ROUND(SUM(sales)) AS sales, ROUND(SUM(profit)) AS profit
        FROM orders
        GROUP BY sub_category
        HAVING SUM(profit) < 0
        ORDER BY profit
    """).fetchall()
    return as_dicts(rows)


@api.get("/api/stats/top-customers", tags=["аналітика"], summary="3. Найбільші клієнти")
def stats_top_customers(
    n: int = Query(default=10, ge=1, le=50, description="Скільки клієнтів: 1…50"),
    db: sqlite3.Connection = Depends(get_db),
) -> list[dict]:
    rows = db.execute("""
        SELECT c.customer_name, c.segment,
               ROUND(SUM(o.sales))                                               AS sales,
               ROUND(SUM(o.sales) * 100.0 / (SELECT SUM(sales) FROM orders), 2)  AS share_pct,
               ROUND(SUM(o.profit))                                              AS profit,
               COUNT(DISTINCT o.order_id)                                        AS orders
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        GROUP BY c.customer_id, c.customer_name, c.segment
        ORDER BY sales DESC
        LIMIT ?
    """, (n,)).fetchall()
    return as_dicts(rows)


@api.get("/api/stats/months", tags=["аналітика"], summary="4. Продажі за місяцями")
def stats_months(db: sqlite3.Connection = Depends(get_db)) -> list[dict]:
    rows = db.execute("""
        SELECT substr(order_month, 6, 2) AS month, ROUND(SUM(sales)) AS sales
        FROM orders
        GROUP BY month
        ORDER BY month
    """).fetchall()
    return as_dicts(rows)


@api.get("/api/stats/sleeping", tags=["аналітика"], summary="5. Клієнти, що не купують")
def stats_sleeping(
    days: int = Query(default=365, ge=30, le=2000, description="Скільки днів без замовлень: 30…2000"),
    db: sqlite3.Connection = Depends(get_db),
) -> list[dict]:
    # «сьогодні» = остання дата в даних Kaggle: так замовлення, додане з майбутньою датою, не зсуне відлік
    rows = db.execute("""
        SELECT c.customer_id, c.customer_name,
               MAX(o.order_date) AS last_order,
               CAST(julianday((SELECT MAX(order_date) FROM orders WHERE source = 'kaggle'))
                    - julianday(MAX(o.order_date)) AS INTEGER) AS days_without_orders
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        GROUP BY c.customer_id, c.customer_name
        HAVING days_without_orders > ?
        ORDER BY days_without_orders DESC
    """, (days,)).fetchall()
    return as_dicts(rows)


# ---------- МОДЕЛЬ: чи буде рядок збитковим ----------
DISCOUNT_STEPS = [0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]      # знижки, які пробуємо для поради


@api.post("/api/predict/loss", tags=["модель"], summary="Чи буде замовлення збитковим")
def predict_loss(data: LossIn) -> LossOut:
    if not MODEL_FILE.exists():
        raise ModelMissing()
    saved = joblib.load(MODEL_FILE)
    model, threshold = saved["model"], saved["threshold"]

    # одна таблиця: перший рядок – знижка користувача, решта – той самий товар з іншими знижками
    line = data.model_dump()
    rows = pd.DataFrame([line] + [line | {"discount": step} for step in DISCOUNT_STEPS])
    risks = model.predict_proba(rows[FEATURES])[:, 1]

    # йдемо від меншої знижки до більшої й зупиняємося на першій ризикованій
    safe_discount = None
    for step, step_risk in zip(DISCOUNT_STEPS, risks[1:]):
        if step_risk >= threshold:
            break
        safe_discount = step

    risk = round(float(risks[0]), 2)
    warning = bool(risks[0] >= threshold)
    log.info("Прогноз: %s, знижка %s -> ризик %s, попередження: %s",
             data.sub_category, data.discount, risk, warning)
    return LossOut(risk=risk, warning=warning, safe_discount=safe_discount, recall=saved["metrics"]["recall"])

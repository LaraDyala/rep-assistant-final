# models.py – ФОРМА ДАНИХ для API (Pydantic).
# Тип поля = правило перевірки: не підходить -> FastAPI сам відповідає 422 з поясненням.
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Customer(BaseModel):
    """Клієнт – як у таблиці customers."""
    customer_id: str
    customer_name: str
    segment: str


class OrderIn(BaseModel):
    """Що надсилає застосунок у POST /api/orders: нове замовлення від торгового представника."""
    customer_id: str = Field(min_length=1, examples=["SM-20320"])
    order_date: date = Field(examples=["2017-12-30"])          # 'РРРР-ММ-ДД'; '30.12.2017' -> 422
    region: Literal["Central", "East", "South", "West"]         # лише одне з чотирьох
    category: Literal["Furniture", "Office Supplies", "Technology"]
    sub_category: str = Field(min_length=1, max_length=50, examples=["Chairs"])
    sales: float = Field(gt=0, examples=[450.0])              # gt = greater than: > 0
    quantity: int = Field(gt=0, examples=[3])
    discount: float = Field(default=0, ge=0, le=1)          # частка від 1: 0.2 = 20 %
    profit: float | None = None                                 # ТП може не знати прибутку


class Order(BaseModel):
    """Що повертає сервер: рядок замовлення + ім'я клієнта (JOIN) + пораховані колонки."""
    row_id: int
    order_id: str
    order_date: str
    customer_id: str
    customer_name: str
    region: str
    category: str
    sub_category: str
    sales: float
    quantity: int
    discount: float
    profit: float | None
    discount_band: str
    margin_pct: float | None
    source: str


class LossIn(BaseModel):
    """Що надсилає застосунок у POST /api/predict/loss: рядок замовлення ДО збереження."""
    category: Literal["Furniture", "Office Supplies", "Technology"]
    sub_category: str = Field(min_length=1, max_length=50, examples=["Chairs"])
    sales: float = Field(gt=0, examples=[450.0])                      # сума більша за 0
    discount: float = Field(default=0, ge=0, le=1, examples=[0.3])   # від 0 до 1 (0.3 = 30 %)


class LossOut(BaseModel):
    """Відповідь моделі."""
    risk: float                      # оцінка ризику від 0 до 1
    warning: bool                    # True – імовірно, буде збиток
    safe_discount: float | None      # найбільша знижка без попередження; None – такої немає
    recall: float                    # яку частку збитків модель упіймала на перевірці

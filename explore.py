# explore.py – ПЕРШИЙ ПОГЛЯД на дані (крок 1 інструкції).
# Запускайте по одній клітинці: над рядком # %% з'явиться Run Cell.
# Що побачите – запишіть собі: це план для prepare.py.

# %%
import pandas as pd

df = pd.read_csv("data/Sample - Superstore.csv", encoding="latin-1")
df.head()

# %%
df.shape                  # скільки рядків і колонок

# %%
df.info()                 # типи колонок: дати прочитались як текст (str)?

# %%
df.isna().sum()           # пропуски в кожній колонці

# %%
df.duplicated().sum()     # повні дублікати (row_id у всіх різний!)

# %%
df.drop(columns="Row ID").duplicated().sum()   # дублікати без урахування Row ID

# %%
df.describe()             # мінімум, максимум: чи є від'ємні продажі, знижка > 1?

# %%
df["Country"].value_counts()    # скільки різних країн?

# %%
df["Postal Code"].head()        # індекс став числом: 01040 -> 1040

# %%
df.groupby("Discount")["Profit"].sum()   # перша підказка для питань: знижка і прибуток


# =====================================================================
# ПИТАННЯ ДО ДАНИХ (крок 4). Спершу запустіть: python prepare.py
# До кожного питання – запит і одне речення висновку.
# =====================================================================

# %%
import sqlite3

import pandas as pd

db = sqlite3.connect("db/superstore.db")
pd.read_sql("SELECT COUNT(*) AS orders_rows FROM orders", db)   # має бути 9993

# %%
# ПИТАННЯ 1 (порівняння груп). Чи окупаються знижки?
pd.read_sql("""
    SELECT discount_band,
           COUNT(*)                                AS rows_count,
           ROUND(SUM(sales))                       AS sales,
           ROUND(SUM(profit))                      AS profit,
           ROUND(SUM(profit) * 100.0 / SUM(sales), 1) AS margin_pct
    FROM orders
    GROUP BY discount_band
    ORDER BY margin_pct DESC
""", db)
# Висновок: знижки не окупаються. Без знижки маржа 29,5 %, до 20 % – 11,9 %, а від 21 % і вище продажі збиткові (21–40 % – мінус 15,3 %, понад 40 % – мінус 77,4 %).

# %%
# ПИТАННЯ 2 (розподіл). Які підкатегорії товарів збиткові?
pd.read_sql("""
    SELECT sub_category,
           ROUND(SUM(sales))  AS sales,
           ROUND(SUM(profit)) AS profit
    FROM orders
    GROUP BY sub_category
    HAVING SUM(profit) < 0
    ORDER BY profit
""", db)
# Висновок: збиткові лише 3 підкатегорії з 17 – Tables (мінус 17,7 тис.), Bookcases (мінус 3,5 тис.) і Supplies (мінус 1,2 тис.); найбільше втрачаємо на столах.

# %%
# ПИТАННЯ 3 (топ-N + JOIN двох таблиць). Хто 10 найбільших клієнтів?
pd.read_sql("""
    SELECT c.customer_name,
           c.segment,
           ROUND(SUM(o.sales))        AS sales,
           ROUND(SUM(o.sales) * 100.0 / (SELECT SUM(sales) FROM orders), 2) AS share_pct,
           ROUND(SUM(o.profit))       AS profit,
           COUNT(DISTINCT o.order_id) AS orders
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    GROUP BY c.customer_id, c.customer_name, c.segment
    ORDER BY sales DESC
    LIMIT 10
""", db)
# Висновок: топ-10 клієнтів дають лише 6,7 % продажів, найбільший – близько 1 %, тож бізнес не залежить від кількох покупців.
# Перший за обігом Sean Miller збитковий (мінус 1 981): 94 % його покупок – зі знижкою понад 40 % (див. питання 1).
# Tamara Chand при меншому обігу дає найбільший прибуток серед усіх 793 клієнтів (8 981). Серед топ-10 сім клієнтів – Consumer.

# %%
# ПИТАННЯ 4 (зміна в часі). У які місяці продають найбільше?
# substr(order_month, 6, 2) бере з '2016-11' лише місяць '11' – так усі листопади 4 років разом
pd.read_sql("""
    SELECT substr(order_month, 6, 2) AS month,
           ROUND(SUM(sales))         AS sales
    FROM orders
    GROUP BY substr(order_month, 6, 2)
    ORDER BY month
""", db)
# Висновок: продажі сезонні – найбільші в листопаді, грудні й вересні, найменші в січні й лютому (у лютому майже вшестеро менше, ніж у листопаді).

# %%
# ПИТАННЯ 5 (бриф торгового представника). Які клієнти «згасли» – не купують понад рік?
# julianday – дата як число днів; різниця двох julianday = кількість днів між датами.
# «Сьогодні» = остання дата в даних (підзапит, як у ДЗ7).
pd.read_sql("""
    SELECT c.customer_name,
           MAX(o.order_date) AS last_order,
           CAST(julianday((SELECT MAX(order_date) FROM orders))
                - julianday(MAX(o.order_date)) AS INTEGER) AS days_without_orders
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    GROUP BY c.customer_id, c.customer_name
    HAVING days_without_orders > 365
    ORDER BY days_without_orders DESC
""", db)
# Висновок: 99 клієнтів (12 % з 793) не купували понад рік, деякі – понад 1000 днів. Це список для ТП: кому зателефонувати й з'ясувати причину.

# %%

# streamlit_app.py – ІНТЕРФЕЙС: аналітика, замовлення й нове замовлення через API.
# Спершу запустіть API (термінал 1):  python -m fastapi dev api.py
# Потім застосунок   (термінал 2):  python -m streamlit run streamlit_app.py
#
# Застосунок НЕ читає базу сам: усі дані – лише через API (requests).
import logging
import os

import pandas as pd
import requests
import streamlit as st

from prepare import LOG_FILE, LOG_FORMAT

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
TIMEOUT = 5                      # секунд: API не відповідає довше -> помилка, а не вічне очікування

REGIONS = ["Central", "East", "South", "West"]
SUB_CATEGORIES = {
    "Furniture": ["Bookcases", "Chairs", "Furnishings", "Tables"],
    "Office Supplies": ["Appliances", "Art", "Binders", "Envelopes", "Fasteners",
                        "Labels", "Paper", "Storage", "Supplies"],
    "Technology": ["Accessories", "Copiers", "Machines", "Phones"],
}

# Streamlit перезапускає файл після кожного кліку. Без перевірки handlers
# кожен перезапуск додавав би ще один обробник, і рядки в app.log дублювалися б.
log = logging.getLogger("ui")
if not log.handlers:
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


class ApiDown(Exception):
    """API не запущено або не відповідає."""


def call_api(method, path, **kwargs):
    """Один запит до API. Немає з'єднання -> ApiDown; решту відповідей повертаємо як є."""
    try:
        return requests.request(method, API_URL + path, timeout=TIMEOUT, **kwargs)
    except requests.exceptions.RequestException as exc:
        log.error("API недоступне: %s %s – %s", method, path, exc)
        raise ApiDown() from exc


def get_json(path, **params):
    """GET -> дані з відповіді. Код не 200 -> показуємо помилку й зупиняємо сторінку."""
    resp = call_api("GET", path, params=params)
    if resp.status_code != 200:
        st.error(f"API відповіло {resp.status_code}: {resp.json().get('detail')}")
        st.stop()
    return resp.json()


def show_validation_errors(resp):
    """422 від API -> зрозумілий список: яке поле і що не так."""
    for err in resp.json()["detail"]:
        field = err["loc"][-1]
        log.warning("Некоректний ввід: %s – %s", field, err["msg"])
        st.error(f"Поле «{field}»: {err['msg']}")


# ---------- СТОРІНКА ----------
st.set_page_config(page_title="Асистент торгового представника", page_icon="📊", layout="wide")
st.title("📊 Асистент торгового представника")
st.caption("Дані: Superstore (Kaggle), продажі 2014–2017. Усі дані – через API.")

try:
    call_api("GET", "/api/health")
except ApiDown:
    st.error(f"API не відповідає за адресою {API_URL}.")
    st.info("Запустіть в окремому терміналі:  python -m fastapi dev api.py  – і оновіть сторінку.")
    st.stop()                    # зупиняємо сторінку: далі без API нічого не покажемо

tab_stats, tab_orders, tab_new = st.tabs(["📈 Аналітика", "📋 Замовлення", "➕ Нове замовлення"])

# ---------- 1. АНАЛІТИКА: 5 питань ----------
with tab_stats:
    st.subheader("1. Чи окупаються знижки?")
    discounts = pd.DataFrame(get_json("/api/stats/discounts"))
    st.bar_chart(discounts, x="discount_band", y="margin_pct", y_label="Маржа, %", x_label="",
                 sort=False)                    # лишаємо порядок з SQL, а не за алфавітом
    st.dataframe(discounts, hide_index=True)
    st.markdown("**Висновок:** знижки понад 20 % роблять продажі збитковими; понад 40 % – маржа −77 %.")

    st.subheader("2. Які підкатегорії збиткові?")
    st.dataframe(pd.DataFrame(get_json("/api/stats/loss-subcategories")), hide_index=True)
    st.markdown("**Висновок:** збиткові 3 підкатегорії з 17, найбільше втрачаємо на столах (Tables).")

    st.subheader("3. Найбільші клієнти")
    n = st.slider("Скільки клієнтів показати", min_value=5, max_value=20, value=10)
    st.dataframe(pd.DataFrame(get_json("/api/stats/top-customers", n=n)), hide_index=True)
    st.markdown("**Висновок:** топ-10 дають лише 6,7 % продажів; найбільший клієнт (Sean Miller) – збитковий через знижки.")

    st.subheader("4. У які місяці продають найбільше?")
    months = pd.DataFrame(get_json("/api/stats/months"))
    st.bar_chart(months, x="month", y="sales", y_label="Продажі, $", x_label="Місяць")
    st.markdown("**Висновок:** пік – листопад, грудень і вересень; лютий майже вшестеро слабший за листопад.")

    st.subheader("5. Хто перестав купувати?")
    days = st.number_input("Днів без замовлень, більше ніж", min_value=30, max_value=2000, value=365, step=30)
    sleeping = pd.DataFrame(get_json("/api/stats/sleeping", days=days))
    st.metric("Клієнтів у списку", len(sleeping))
    st.dataframe(sleeping, hide_index=True)
    st.markdown("**Висновок:** 99 клієнтів не купували понад рік – це список дзвінків для торгового представника.")

# ---------- 2. ЗАМОВЛЕННЯ: фільтри ----------
with tab_orders:
    col1, col2, col3, col4 = st.columns(4)
    region = col1.selectbox("Регіон", ["усі"] + REGIONS)
    category = col2.selectbox("Категорія", ["усі"] + list(SUB_CATEGORIES))
    source = col3.selectbox("Джерело", ["усі", "kaggle", "user"])
    limit = col4.number_input("Скільки рядків", min_value=1, max_value=500, value=50)

    params = {"limit": limit}
    if region != "усі":
        params["region"] = region
    if category != "усі":
        params["category"] = category
    if source != "усі":
        params["source"] = source

    orders = get_json("/api/orders", **params)
    if not orders:
        log.warning("Фільтр нічого не знайшов: %s", params)
        st.info("За цими фільтрами замовлень немає. Змініть фільтри.")
    else:
        st.dataframe(pd.DataFrame(orders), hide_index=True)

    # видалити можна лише своє (source = user) – API все одно перевірить і відповість 403
    mine = get_json("/api/orders", source="user", limit=500)
    if mine:
        st.subheader("Видалити своє замовлення")
        labels = {f"{o['order_id']} – {o['customer_name']}, {o['sales']} $": o["row_id"] for o in mine}
        chosen = st.selectbox("Замовлення", list(labels))
        if st.button("Видалити", type="secondary"):
            resp = call_api("DELETE", f"/api/orders/{labels[chosen]}")
            if resp.status_code == 204:
                log.info("Видалено через інтерфейс: %s", chosen)
                st.success("Видалено.")
                st.rerun()
            else:
                st.error(f"Не вдалося видалити: {resp.json().get('detail')}")

# ---------- 3. НОВЕ ЗАМОВЛЕННЯ: форма -> POST ----------
with tab_new:
    if "added" in st.session_state:
        st.success(st.session_state.pop("added"))        # показати один раз і забути

    customers = get_json("/api/customers")
    names = {f"{c['customer_name']} ({c['customer_id']})": c["customer_id"] for c in customers}

    category = st.selectbox("Категорія товару", list(SUB_CATEGORIES), key="new_category")
    with st.form("new_order"):
        customer = st.selectbox("Клієнт", list(names))
        col1, col2 = st.columns(2)
        order_date = col1.date_input("Дата замовлення", value=pd.Timestamp("2017-12-30"))
        region = col2.selectbox("Регіон", REGIONS, key="new_region")
        sub_category = st.selectbox("Підкатегорія", SUB_CATEGORIES[category])
        col1, col2, col3 = st.columns(3)
        sales = col1.number_input("Сума продажу, $", min_value=0.0, value=100.0, step=10.0)
        quantity = col2.number_input("Кількість, шт.", min_value=0, value=1, step=1)
        discount_pct = col3.slider("Знижка, %", min_value=0, max_value=80, value=0, step=5)
        # value=None – поле порожнє; лишили порожнім -> None -> у базі NULL, маржа не рахується
        profit = st.number_input("Прибуток, $ (невідомий – лиште порожнім)", value=None, step=10.0)
        submitted = st.form_submit_button("Додати замовлення", type="primary")
        check = st.form_submit_button("Перевірити знижку")      # друга кнопка тієї самої форми

    if submitted:
        body = {
            "customer_id": names[customer],
            "order_date": order_date.isoformat(),          # дата -> текст 'РРРР-ММ-ДД' для JSON
            "region": region,
            "category": category,
            "sub_category": sub_category,
            "sales": sales,
            "quantity": quantity,
            "discount": discount_pct / 100,                # 20 % -> 0.2, як у базі
            "profit": profit,
        }
        resp = call_api("POST", "/api/orders", json=body)
        if resp.status_code == 201:          # створено
            order = resp.json()
            log.info("Додано через інтерфейс: %s для %s", order["order_id"], order["customer_name"])
            margin = "прибуток не вказано" if order["margin_pct"] is None else f"маржа {order['margin_pct']} %"
            # «Аналітика» намальована ще до POST, тож перезапускаємо сторінку, щоб числа оновилися.
            # Повідомлення кладемо в session_state: звичайні змінні rerun стирає, а його – ні.
            st.session_state["added"] = (f"Додано {order['order_id']}: {order['discount_band']}, {margin}. "
                                         "Відкрийте «Аналітику» – запис уже там.")
            st.rerun()
        elif resp.status_code == 422:        # дані не пройшли перевірку
            show_validation_errors(resp)
        else:
            st.error(f"API відповіло {resp.status_code}: {resp.json().get('detail')}")

    # ---------- ПЕРЕВІРКА ЗНИЖКИ: лише прогноз, у базу нічого не пишемо ----------
    if check:
        resp = call_api("POST", "/api/predict/loss", json={
            "category": category,
            "sub_category": sub_category,
            "sales": sales,
            "discount": discount_pct / 100,
        })
        if resp.status_code == 200:
            result = resp.json()
            if result["warning"]:
                st.warning(f"⚠️ Ймовірно, буде збиток (ризик {result['risk']} з 1).")
            else:
                st.success(f"✅ Збитку не очікуємо (ризик {result['risk']} з 1).")
            if result["safe_discount"] is None:
                st.info("Безпечної знижки для цього товару модель не бачить.")
            else:
                st.info(f"Найбільша безпечна знижка: {result['safe_discount']:.0%}")
            st.caption(f"На перевірці модель упіймала {result['recall']:.0%} збиткових рядків. "
                       "Це підказка, рішення приймає людина.")
        elif resp.status_code == 422:
            show_validation_errors(resp)
        else:
            st.error(f"API відповіло {resp.status_code}: {resp.json().get('detail')}")

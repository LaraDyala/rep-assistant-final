# tests/test_api.py – перевірка API без запуску сервера (TestClient).
# Кожен тест працює з КОПІЄЮ бази в тимчасовій папці, тож справжню базу не змінює.
# Перед тестами потрібна база:  python prepare.py      Запуск:  python -m pytest -v
import shutil

import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_db = tmp_path / "test.db"
    shutil.copy(api.DB_FILE, test_db)
    monkeypatch.setattr(api, "DB_FILE", test_db)       # API тепер бачить копію
    return TestClient(api.api)


NEW_ORDER = {
    "customer_id": "SM-20320",
    "order_date": "2017-12-30",
    "region": "West",
    "category": "Furniture",
    "sub_category": "Chairs",
    "sales": 450.0,
    "quantity": 3,
    "discount": 0.5,
    "profit": -90.0,
}


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_filter_by_region(client):
    rows = client.get("/api/orders", params={"region": "West", "limit": 20}).json()
    assert len(rows) == 20
    assert all(r["region"] == "West" for r in rows)


def test_empty_filter_returns_empty_list(client):
    resp = client.get("/api/orders", params={"region": "Mars"})
    assert resp.status_code == 200
    assert resp.json() == []


def test_order_not_found(client):
    assert client.get("/api/orders/999999").status_code == 404


def test_create_order_and_see_it_in_analytics(client):
    before = client.get("/api/stats/top-customers", params={"n": 1}).json()[0]
    resp = client.post("/api/orders", json=NEW_ORDER)
    assert resp.status_code == 201
    order = resp.json()
    assert order["source"] == "user"
    assert order["discount_band"] == "понад 40 %"
    assert order["margin_pct"] == -20.0
    after = client.get("/api/stats/top-customers", params={"n": 1}).json()[0]
    assert after["customer_name"] == "Sean Miller"
    assert after["sales"] == before["sales"] + 450


def test_create_order_bad_data_422(client):
    bad = NEW_ORDER | {"sales": -5, "region": "Mars"}
    assert client.post("/api/orders", json=bad).status_code == 422


def test_create_order_unknown_customer_404(client):
    assert client.post("/api/orders", json=NEW_ORDER | {"customer_id": "XX-00000"}).status_code == 404


def test_delete_only_user_orders(client):
    assert client.delete("/api/orders/1").status_code == 403
    row_id = client.post("/api/orders", json=NEW_ORDER).json()["row_id"]
    assert client.delete(f"/api/orders/{row_id}").status_code == 204
    assert client.get(f"/api/orders/{row_id}").status_code == 404


def test_no_database_503(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB_FILE", tmp_path / "missing.db")
    resp = TestClient(api.api).get("/api/orders")
    assert resp.status_code == 503


def test_order_ids_stay_unique_after_delete(client):
    first = client.post("/api/orders", json=NEW_ORDER).json()
    second = client.post("/api/orders", json=NEW_ORDER).json()
    client.delete(f"/api/orders/{first['row_id']}")
    third = client.post("/api/orders", json=NEW_ORDER).json()
    assert third["order_id"] != second["order_id"]


def test_order_id_matches_row_id(client):
    order = client.post("/api/orders", json=NEW_ORDER).json()
    assert order["order_id"] == f"USR-{order['row_id']}"


# ---------- МОДЕЛЬ (потрібен файл моделі: python train_model.py) ----------
def test_predict_paper_without_discount_is_ok(client):
    line = {"category": "Office Supplies", "sub_category": "Paper", "sales": 60, "discount": 0}
    result = client.post("/api/predict/loss", json=line).json()
    assert result["warning"] is False


def test_predict_table_with_big_discount_warns(client):
    line = {"category": "Furniture", "sub_category": "Tables", "sales": 450, "discount": 0.5}
    result = client.post("/api/predict/loss", json=line).json()
    assert result["warning"] is True
    assert result["safe_discount"] < 0.5


def test_predict_bad_discount_422(client):
    # знижка 5 = 500 % – такого не буває
    line = {"category": "Furniture", "sub_category": "Tables", "sales": 450, "discount": 5}
    assert client.post("/api/predict/loss", json=line).status_code == 422


def test_no_model_503(client, tmp_path, monkeypatch):
    # підміняємо шлях до моделі на файл, якого немає (так само, як client підміняє базу)
    monkeypatch.setattr(api, "MODEL_FILE", tmp_path / "missing.joblib")
    line = {"category": "Furniture", "sub_category": "Tables", "sales": 450, "discount": 0.5}
    assert client.post("/api/predict/loss", json=line).status_code == 503

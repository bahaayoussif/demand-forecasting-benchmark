import numpy as np
from fastapi.testclient import TestClient

from app import forecast
from app.main import app

client = TestClient(app)


def test_metrics():
    a, p = np.array([10.0, 20.0]), np.array([12.0, 16.0])
    assert forecast.mae(a, p) == 3.0
    assert forecast.smape(a, a) == 0.0


def test_seasonal_naive_repeats_last_week():
    train = np.arange(1, 15, dtype=float)
    assert forecast.seasonal_naive(train, 9).tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9]


def test_benchmark_endpoint():
    item = client.get("/api/items").json()["items"][0]
    body = client.get("/api/benchmark", params={"item_id": item, "horizon": 14}).json()
    assert len(body["results"]) == 5 and len(body["actual"]) == 14
    maes = [r["mae"] for r in body["results"]]
    assert maes == sorted(maes) and all(np.isfinite(maes))
    assert body["winner"] == body["results"][0]["model"]


def test_unknown_item():
    assert client.get("/api/benchmark", params={"item_id": "nope"}).status_code == 404

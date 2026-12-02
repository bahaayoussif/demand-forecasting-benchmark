"""Five forecasters compared on the same hold-out window.

Classical: seasonal naive, moving average, Holt-Winters.
Machine learning: gradient boosting and a small neural network, both on lag features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASON = 7
LAGS = (7, 14, 21, 28)


def load_sales(path: Path) -> pd.DataFrame:
    """Long format: date, item_id, sales."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["item_id", "date"]).reset_index(drop=True)


# ---------- classical models ----------
def seasonal_naive(train: np.ndarray, horizon: int) -> np.ndarray:
    last = train[-SEASON:]
    return np.array([last[i % SEASON] for i in range(horizon)], dtype=float)


def moving_average(train: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    return np.full(horizon, train[-window:].mean(), dtype=float)


def holt_winters(train: np.ndarray, horizon: int, alpha=0.3, beta=0.05, gamma=0.2) -> np.ndarray:
    """Additive Holt-Winters with a weekly season."""
    season = np.array([train[i::SEASON][:4].mean() for i in range(SEASON)]) - train[: SEASON * 4].mean()
    level, trend = train[:SEASON].mean(), 0.0
    for t, y in enumerate(train):
        s = season[t % SEASON]
        prev = level
        level = alpha * (y - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
        season[t % SEASON] = gamma * (y - level) + (1 - gamma) * s
    n = len(train)
    return np.array([level + (h + 1) * trend + season[(n + h) % SEASON] for h in range(horizon)])


# ---------- machine learning models on lag features ----------
def _row(history: np.ndarray, t: int) -> list[float]:
    """Features for predicting position t from values before t."""
    lags = [history[t - lag] for lag in LAGS]
    return lags + [history[t - 7 : t].mean(), history[t - 28 : t].mean(), t % SEASON]


def _fit_predict(model, train: np.ndarray, horizon: int) -> np.ndarray:
    start = max(LAGS)
    X = np.array([_row(train, t) for t in range(start, len(train))])
    y = train[start:]
    model.fit(X, y)
    history = list(train)
    for _ in range(horizon):  # recursive: each prediction feeds the next step
        arr = np.array(history)
        history.append(float(model.predict(np.array([_row(arr, len(arr))]))[0]))
    return np.array(history[len(train):])


def gradient_boosting(train: np.ndarray, horizon: int) -> np.ndarray:
    return _fit_predict(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=0), train, horizon)


def neural_network(train: np.ndarray, horizon: int) -> np.ndarray:
    model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=2000, early_stopping=True, random_state=0))
    return _fit_predict(model, train, horizon)


MODELS = {
    "Seasonal naive": seasonal_naive,
    "Moving average": moving_average,
    "Holt-Winters": holt_winters,
    "Gradient boosting": gradient_boosting,
    "Neural network (MLP)": neural_network,
}


# ---------- evaluation ----------
def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - pred)))


def smape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = (np.abs(actual) + np.abs(pred)) / 2
    return float(100 * np.mean(np.where(denom == 0, 0, np.abs(actual - pred) / np.where(denom == 0, 1, denom))))


def benchmark(series: pd.Series, horizon: int = 28) -> dict:
    """Hold out the last `horizon` days, forecast them with every model, score each."""
    values = series.to_numpy(dtype=float)
    if len(values) < horizon + 120:
        raise ValueError("Need at least 120 days of history before the hold-out window.")
    train, test = values[:-horizon], values[-horizon:]
    results = []
    for name, fn in MODELS.items():
        pred = np.clip(fn(train, horizon), 0, None)
        results.append({"model": name, "mae": mae(test, pred), "smape": smape(test, pred), "forecast": pred.round(2).tolist()})
    results.sort(key=lambda r: r["mae"])
    context = 90
    return {
        "horizon": horizon,
        "history": values[-(horizon + context):-horizon].round(2).tolist(),
        "actual": test.round(2).tolist(),
        "results": results,
        "winner": results[0]["model"],
    }

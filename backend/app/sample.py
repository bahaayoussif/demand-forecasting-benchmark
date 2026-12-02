"""Synthetic daily sales with trend, weekly season, promotions and noise."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample(path: Path, items: int = 6, days: int = 730, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    rows = []
    for i in range(items):
        base = rng.uniform(20, 120)
        trend = np.linspace(0, rng.uniform(-10, 30), days)
        weekly = rng.uniform(5, 25) * np.sin(2 * np.pi * (np.arange(days) % 7) / 7 + rng.uniform(0, 6))
        yearly = rng.uniform(0, 15) * np.sin(2 * np.pi * np.arange(days) / 365 + rng.uniform(0, 6))
        promo = (rng.random(days) < 0.04) * rng.uniform(15, 40)
        noise = rng.normal(0, base * 0.08, days)
        sales = np.clip(base + trend + weekly + yearly + promo + noise, 0, None).round()
        rows.append(pd.DataFrame({"date": dates, "item_id": f"SAMPLE_ITEM_{i + 1}", "sales": sales}))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(path, index=False)

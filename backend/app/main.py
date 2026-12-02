"""FastAPI service for the forecasting benchmark."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from . import forecast, sample

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.getenv("SALES_CSV", ROOT / "data" / "sample_sales.csv"))

app = FastAPI(title="Demand Forecasting Benchmark")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache
def sales():
    if not DATA_PATH.exists():
        sample.make_sample(DATA_PATH)
    return forecast.load_sales(DATA_PATH)


@lru_cache(maxsize=256)
def run(item_id: str, horizon: int) -> dict:
    df = sales()
    series = df.loc[df.item_id == item_id, "sales"]
    if series.empty:
        raise KeyError(item_id)
    return forecast.benchmark(series, horizon)


@app.get("/api/items")
def items():
    df = sales()
    return {"items": sorted(df.item_id.unique().tolist()), "is_sample": DATA_PATH.name == "sample_sales.csv"}


@app.get("/api/benchmark")
def benchmark(item_id: str, horizon: int = Query(28, ge=7, le=56)):
    try:
        return {"item_id": item_id, **run(item_id, horizon)}
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown item: {item_id}")
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))


@app.get("/api/leaderboard")
def leaderboard(horizon: int = Query(28, ge=7, le=56)):
    """Average error of each model across every item, plus how often it won."""
    totals: dict[str, dict] = {}
    item_ids = sorted(sales().item_id.unique().tolist())
    for item_id in item_ids:
        result = run(item_id, horizon)
        for r in result["results"]:
            t = totals.setdefault(r["model"], {"model": r["model"], "mae": 0.0, "smape": 0.0, "wins": 0})
            t["mae"] += r["mae"] / len(item_ids)
            t["smape"] += r["smape"] / len(item_ids)
            t["wins"] += int(r["model"] == result["winner"])
    return {"items": len(item_ids), "leaderboard": sorted(totals.values(), key=lambda t: t["mae"])}

"""Convert the Kaggle M5 files to the long CSV this project reads.

Download `sales_train_validation.csv` and `calendar.csv` from the M5 Forecasting
- Accuracy competition on Kaggle, then:

    python scripts/prepare_m5.py --m5-dir /path/to/m5 --items 50
    SALES_CSV=data/m5_sales.csv uvicorn app.main:app --reload
"""
import argparse
from pathlib import Path

import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-dir", required=True, type=Path)
    parser.add_argument("--items", type=int, default=50, help="keep the N best-selling series")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "m5_sales.csv")
    args = parser.parse_args()

    wide = pd.read_csv(args.m5_dir / "sales_train_validation.csv")
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    top = wide.assign(total=wide[day_cols].sum(axis=1)).nlargest(args.items, "total")
    long = top.melt(id_vars=["id"], value_vars=day_cols, var_name="d", value_name="sales")
    calendar = pd.read_csv(args.m5_dir / "calendar.csv", usecols=["d", "date"])
    out = long.merge(calendar, on="d").rename(columns={"id": "item_id"})[["date", "item_id", "sales"]]
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out):,} rows for {args.items} series to {args.out}")

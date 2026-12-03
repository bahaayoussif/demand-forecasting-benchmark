# Demand Forecasting Benchmark

**Portfolio role:** Data Scientist

Five forecasters predict the same hold-out window for each product: seasonal naive, moving average, Holt-Winters, gradient boosting and a small neural network. The page shows the forecasts, the error table and a leaderboard across all items.

Stack: Python, FastAPI, React (Vite).

## Run it

Backend (Python 3.10+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (Node 18+), in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` calls to the backend on port 8000.
Interactive API docs are at http://localhost:8000/docs.

Tests:

```bash
cd backend && pytest
```

## Run it with Docker

```bash
docker compose up --build
```

Open http://localhost:8080 (API docs at http://localhost:8000/docs).

Both images build and start with Docker 29.9.3. The page, `/api/items`,
`/api/benchmark` and `/api/leaderboard` all answer through nginx on port 8080,
and the four backend tests pass inside the backend container.

## Results on the bundled sample

`GET /api/leaderboard?horizon=28`: 6 items, last 28 days held out, averaged
across items.

| Model | MAE | sMAPE (%) | Wins |
| --- | ---: | ---: | ---: |
| Holt-Winters | 4.75 | 8.19 | 4 |
| Gradient boosting | 5.32 | 9.20 | 1 |
| Seasonal naive | 6.38 | 10.08 | 1 |
| Neural network (MLP) | 8.35 | 14.34 | 0 |
| Moving average | 10.20 | 18.83 | 0 |

Measured with scikit-learn 1.9.1, numpy 2.5.5 and pandas 3.1.2, with identical
numbers on Python 3.13 (host) and Python 3.12 (container). `requirements.txt`
does not pin versions, so other releases may shift the two learned models
slightly.

The first leaderboard request trains every model for every item and took about
6.6 s in the container; one benchmark request took about 1.5 s. Results are
cached in memory after that.

## How it works

- `app/forecast.py`: the five models, MAE and sMAPE, and the hold-out benchmark.
- `app/main.py`: `GET /api/items`, `GET /api/benchmark?item_id=&horizon=`, `GET /api/leaderboard`.
- `scripts/prepare_m5.py`: converts the M5 files to the long CSV the app reads.

## Use real data

The project runs immediately on a small bundled sample. To switch to real data:

Download `sales_train_validation.csv` and `calendar.csv` from **M5 Forecasting - Accuracy** (Kaggle).

```bash
cd backend
python scripts/prepare_m5.py --m5-dir /path/to/m5 --items 50
SALES_CSV=data/m5_sales.csv uvicorn app.main:app --reload
```

## What is real and what is not

- The bundled series are **synthetic** (trend + weekly season + noise). Rankings on them do not transfer to real retail data.
- The neural network is a scikit-learn MLP on lag features, not a sequence model. Swap in an LSTM or N-BEATS if you want a true deep-learning comparison.
- One hold-out window per item. A rolling-origin evaluation would be more robust.
- `prepare_m5.py` follows the published M5 file layout but was not run against the real files here.

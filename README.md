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

Open http://localhost:8080 (API docs at http://localhost:8000/docs). The
Docker files were written carefully but could not be built in the environment
that produced this project, so treat the first build as a test.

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

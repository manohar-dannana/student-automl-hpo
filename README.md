# Student AutoML & HPO Platform

A single-repository Student Performance AutoML platform with a bundled local
dataset, scikit-learn model selection, Optuna/TPE optimization, a FastAPI
service, and a Streamlit dashboard. Local CSV files are used first; KaggleHub
is only needed when the requested bundled dataset is unavailable.

## Project layout

```text
data/          Bundled student-por.csv (student-mat.csv is optional)
src/           Dataset loading, cross-validation selection, and optimization
backend/       FastAPI endpoints and in-memory background-job tracking
frontend/      Streamlit dashboard
artifacts/     Generated joblib models and optimization reports
archive/       Older Telco Churn benchmark
```

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Debian-based Streamlit Cloud images, `packages.txt` installs `libgomp1` for
LightGBM/XGBoost. On macOS, install the OpenMP runtime if required:

```bash
brew install libomp
```

Run cross-validated model selection and local hyperparameter optimization:

```bash
python -m src.selection
python -m src.optimization
```

The CLI commands default to the bundled Portuguese dataset and do not contact
Kaggle. Pass `--language math` and provide `data/student-mat.csv` to use the
math records. Both commands accept `--data-path` for an alternate dataset.
Optimization saves the fitted pipeline and trial summary in `artifacts/`.
By default the optimizer runs 30 trials with 3-fold CV, a 20% holdout, prior
grades enabled, and saves `artifacts/best_model.joblib`. For example:

```bash
python -m src.optimization \
  --algorithm XGBoost \
  --optimizer optuna_tpe \
  --n-trials 100 \
  --cv-folds 5 \
  --test-size 0.25 \
  --no-include-prior-grades \
  --random-state 7 \
  --search-bounds '{"n_estimators":[100,500],"max_depth":[3,8],"learning_rate":[0.01,0.2],"reg_alpha":[0,5]}'
```

Optimizer choices are `optuna_tpe`, `random_search`, and `genetic_algorithm`.
The Python optimizer returns `(best_params, metrics, history)`; history has
`trial_number`, `params`, and `objective_score` fields for convergence charts.
The API includes these metrics and trial records in completed optimization
jobs, and the dashboard plots the CV-RMSE convergence curve.

## API and dashboard

Start the API from the repository root:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Available routes are `GET /health`, `POST /api/v1/select`,
`POST /api/v1/optimize`, `GET /api/v1/jobs/{job_id}`, and
`POST /api/v1/predict`. Optimization runs as a FastAPI background task,
updates job progress and trial history, and supports Optuna TPE, Optuna random
search, and a DEAP genetic algorithm. Prediction uses the latest saved model
artifact. The included in-memory job tracker is intended for a single API
worker; use a shared queue/store such as Redis before scaling to multiple
workers. Render's free service filesystem is ephemeral, so prediction may ask
you to run optimization again after a restart clears saved model artifacts.
The dashboard waits up to 90 seconds for backend requests to allow for a
Render cold start; the UI defaults to 15 optimization trials.

In another terminal, launch the dashboard:

```bash
streamlit run frontend/app.py
```

Set `API_BASE_URL` in Streamlit secrets or the environment when the API is not
at `http://127.0.0.1:8000`. Copy `.env.example` to `.env` as a starting point.
The dashboard offers dataset exploration, five-model benchmarking,
background HPO with progress/convergence charts and downloadable results, and
an interactive G3 predictor.

## Deployment

- **Render:** create a Blueprint from this repository using `render.yaml`, or
  create a Python web service with build command
  `pip install -r requirements.txt`, start command
  `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, and environment
  variable `PYTHON_VERSION=3.12.7`. The `/health` route is configured as the
  service health check. Free instances may sleep when idle and take time to
  wake on their next request.
- **Railway:** deploy the API from the repository root with
  `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
- **Streamlit Community Cloud:** select `frontend/app.py` as the entry point
  and set `API_BASE_URL` to the deployed API URL in app secrets/environment.
  The root `requirements.txt` and `packages.txt` install Python/system
  dependencies.

## Dataset

`data/student-por.csv` is bundled for reliable offline/cloud execution. The
original Student Performance data uses `G1`, `G2`, and `G3` as period/final
grades. When a bundled file is absent, `src.data` can retrieve the dataset
through KaggleHub; configure Kaggle credentials only if that fallback is
needed.

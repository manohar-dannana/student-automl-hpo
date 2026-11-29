from __future__ import annotations

import json
import os
import sys
from math import isfinite
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from src.data import DATA_DIR, load_student_data

load_dotenv()
try:
    API_BASE_URL = st.secrets.get(
        "API_BASE_URL", "http://127.0.0.1:8000"
    )
except StreamlitSecretNotFoundError:
    API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
API_BASE_URL = API_BASE_URL.rstrip("/")
API_V1_URL = f"{API_BASE_URL}/api/v1"

DATASET_FILES = {
    "Portuguese": ("portuguese", "student-por.csv"),
    "Math": ("math", "student-mat.csv"),
}
AVAILABLE_DATASETS = [
    label
    for label, (_, filename) in DATASET_FILES.items()
    if (DATA_DIR / filename).is_file()
]

OPTIMIZERS = {
    "Optuna TPE": "optuna_tpe",
    "Random search": "random_search",
    "Genetic algorithm": "genetic_algorithm",
}
ALGORITHMS = [
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "SVR",
    "Linear Regression",
]

st.set_page_config(
    page_title="Student AutoML",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_dataset(language: str) -> pd.DataFrame:
    return load_student_data(DATA_DIR, language)


def api_request(
    method: str,
    endpoint: str,
    *,
    timeout: float = 30.0,
    **kwargs: Any,
) -> dict[str, Any] | None:
    try:
        response = httpx.request(
            method,
            f"{API_V1_URL}{endpoint}",
            timeout=timeout,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        st.error(f"Backend request failed: {exc}")
        return None


def parameter_bounds(algorithm: str) -> dict[str, list[Any]]:
    definitions: dict[str, tuple[int | float, int | float, int | float]] = {
        "n_estimators": (50, 1500, 50),
        "max_depth": (2, 30, 1),
        "learning_rate": (0.005, 0.3, 0.005),
        "reg_alpha": (0.0, 10.0, 0.1),
        "reg_lambda": (0.0, 10.0, 0.1),
        "min_samples_split": (2, 20, 1),
        "min_samples_leaf": (1, 10, 1),
        "num_leaves": (5, 150, 1),
        "subsample": (0.5, 1.0, 0.05),
        "colsample_bytree": (0.5, 1.0, 0.05),
        "min_child_weight": (1, 20, 1),
        "gamma": (0.0, 10.0, 0.1),
        "C": (0.01, 100.0, 0.1),
        "epsilon": (0.001, 2.0, 0.01),
        "gamma_svr": (0.0001, 1.0, 0.001),
    }
    parameters_by_algorithm = {
        "Random Forest": [
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
        ],
        "XGBoost": [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "gamma",
            "reg_alpha",
            "reg_lambda",
        ],
        "LightGBM": [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "num_leaves",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
        ],
        "SVR": ["C", "epsilon", "gamma_svr"],
        "Linear Regression": [],
    }
    categorical = (
        st.sidebar.multiselect(
            "max_features choices",
            ["sqrt", "log2", 1.0],
            default=["sqrt", "log2", 1.0],
            format_func=lambda value: str(value),
            key="bound_max_features",
        )
        if algorithm == "Random Forest"
        else []
    )
    bounds: dict[str, list[Any]] = {}
    for name in parameters_by_algorithm[algorithm]:
        if name == "gamma_svr":
            label, parameter_name = "gamma", "gamma"
        else:
            label, parameter_name = name.replace("_", " "), name
        minimum, maximum, step = definitions[name]
        initial = {
            "n_estimators": (100, 1000),
            "max_depth": (3, 12 if algorithm != "Random Forest" else 30),
            "learning_rate": (0.01, 0.3),
            "reg_alpha": (0.0, 10.0),
            "reg_lambda": (0.0, 10.0),
            "min_samples_split": (2, 20),
            "min_samples_leaf": (1, 10),
            "num_leaves": (10, 100),
            "subsample": (0.5, 1.0),
            "colsample_bytree": (0.5, 1.0),
            "min_child_weight": (1, 10),
            "gamma": (0.0, 5.0),
            "C": (0.1, 100.0),
            "epsilon": (0.01, 1.0),
            "gamma_svr": (0.0001, 1.0),
        }[name]
        chosen = st.sidebar.slider(
            f"{label.title()} bounds",
            min_value=minimum,
            max_value=maximum,
            value=initial,
            step=step,
            key=f"bounds_{algorithm}_{name}",
        )
        bounds[parameter_name] = [chosen[0], chosen[1]]
    if categorical:
        bounds["max_features"] = categorical
    return bounds


st.title("Student Performance AutoML")
st.caption(f"Backend: {API_BASE_URL}")

with st.sidebar:
    st.header("Experiment Controls")
    if not AVAILABLE_DATASETS:
        st.error("No bundled student dataset is available in data/.")
        st.stop()
    dataset_label = st.selectbox("Dataset", AVAILABLE_DATASETS)
    language, _ = DATASET_FILES[dataset_label]
    include_prior_grades = st.checkbox(
        "Include prior grades G1/G2", value=True
    )
    cv_folds = st.slider("CV folds", min_value=3, max_value=10, value=5)
    optimizer_label = st.selectbox("Optimizer", list(OPTIMIZERS))
    optimizer = OPTIMIZERS[optimizer_label]
    n_trials = st.number_input(
        "Trial count", min_value=1, max_value=300, value=15, step=1
    )
    algorithm = st.selectbox("Optimization algorithm", ALGORITHMS)
    search_bounds = parameter_bounds(algorithm)
    test_size = st.slider(
        "Holdout test size", min_value=0.1, max_value=0.5, value=0.2, step=0.05
    )
    random_state = st.number_input(
        "Random state", min_value=0, max_value=2_147_483_647, value=42
    )

data = load_dataset(language)

explorer_tab, selection_tab, optimization_tab, predictor_tab = st.tabs(
    [
        "Dataset Explorer",
        "Layer 1 — Algorithm Selection",
        "Layer 2 — Hyperparameter Optimization",
        "Live Grade Predictor",
    ]
)

with explorer_tab:
    st.subheader(f"{dataset_label} student records")
    rows_col, columns_col, missing_col = st.columns(3)
    rows_col.metric("Rows", f"{data.shape[0]:,}")
    columns_col.metric("Columns", data.shape[1])
    missing_col.metric("Missing values", int(data.isna().sum().sum()))
    st.dataframe(data.head(20), width="stretch")

    left, right = st.columns(2)
    with left:
        column = st.selectbox("Feature distribution", data.columns, key="distribution")
        if pd.api.types.is_numeric_dtype(data[column]):
            chart = px.histogram(data, x=column, nbins=25, title=f"{column} distribution")
        else:
            distribution = (
                data[column].astype(str).value_counts().rename_axis(column).reset_index(name="count")
            )
            chart = px.bar(
                distribution,
                x=column,
                y="count",
                title=f"{column} distribution",
            )
        st.plotly_chart(chart, width="stretch")
    with right:
        numeric_data = data.select_dtypes(include="number")
        if numeric_data.shape[1] > 1:
            correlation = numeric_data.corr()
            heatmap = px.imshow(
                correlation,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Numeric feature correlation",
            )
            st.plotly_chart(heatmap, width="stretch")
        else:
            st.info("A correlation heatmap requires multiple numeric features.")
    st.subheader("Missing values by feature")
    missing = data.isna().sum().sort_values(ascending=False)
    if missing.gt(0).any():
        st.dataframe(
            missing[missing.gt(0)].rename("missing_values").to_frame(),
            width="stretch",
        )
    else:
        st.success("No missing values detected in this dataset.")

with selection_tab:
    st.subheader("Cross-validated benchmark")
    st.write(
        "Rank the five regression candidates using the shared experiment controls."
    )
    if st.button("Run Layer 1 benchmark", type="primary"):
        result = api_request(
            "POST",
            "/select",
            json={
                "task": "regression",
                "language": language,
                "include_prior_grades": include_prior_grades,
                "folds": cv_folds,
                "random_state": random_state,
            },
            timeout=180.0,
        )
        if result:
            st.session_state["selection_result"] = result

    selection_result = st.session_state.get("selection_result")
    if selection_result:
        scores = pd.DataFrame(selection_result["scores"])
        st.success(f"Selected model: {selection_result['selected_algorithm']}")
        st.write(selection_result["explanation"])
        st.dataframe(scores, width="stretch", hide_index=True)
        metric_names = {
            "primary_metric": "RMSE",
            "extra_metric": "MAE",
            "secondary_metric": "R²",
            "cv_time_seconds": "CV time (seconds)",
        }
        metric_data = scores.melt(
            id_vars="algorithm",
            value_vars=list(metric_names),
            var_name="metric",
            value_name="value",
        )
        metric_data["metric"] = metric_data["metric"].map(metric_names)
        chart = px.bar(
            metric_data,
            x="algorithm",
            y="value",
            color="algorithm",
            facet_col="metric",
            facet_col_wrap=2,
            title="Candidate model comparison",
            height=650,
        )
        chart.for_each_yaxis(lambda axis: axis.update(matches=None))
        st.plotly_chart(chart, width="stretch")
        st.download_button(
            "Download benchmark CSV",
            scores.to_csv(index=False).encode("utf-8"),
            file_name="student_model_benchmark.csv",
            mime="text/csv",
        )


def trial_parameter_importance(
    history: list[dict[str, Any]],
) -> pd.DataFrame:
    records = pd.DataFrame(
        [
            {**trial["params"], "objective_score": trial["objective_score"]}
            for trial in history
        ]
    )
    importances: list[dict[str, Any]] = []
    target = records["objective_score"]
    for parameter in records.columns.drop("objective_score"):
        values = records[parameter]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 1:
            importance = abs(float(values.corr(target, method="spearman")))
        elif values.nunique() > 1:
            overall_mean = float(target.mean())
            total_variance = float(((target - overall_mean) ** 2).sum())
            between_variance = sum(
                len(group) * (float(group.mean()) - overall_mean) ** 2
                for _, group in target.groupby(values)
            )
            importance = between_variance / total_variance if total_variance else 0.0
        else:
            importance = 0.0
        if not isfinite(importance):
            importance = 0.0
        importances.append({"parameter": parameter, "importance": importance})
    if not importances:
        return pd.DataFrame(columns=["parameter", "importance"])
    return pd.DataFrame(importances).sort_values("importance", ascending=False)


@st.fragment(run_every="2s")
def render_job_progress() -> None:
    job_id = st.session_state.get("optimization_job_id")
    if not job_id:
        st.info("Configure the experiment in the sidebar and start an optimization.")
        return
    cached = st.session_state.get("optimization_job_response")
    if (
        cached
        and cached["job_id"] == job_id
        and cached["status"] in {"completed", "failed"}
    ):
        result = cached
    else:
        result = api_request("GET", f"/jobs/{job_id}", timeout=10.0)
        if result is None:
            return
        st.session_state["optimization_job_response"] = result
    st.caption(f"Job ID: `{job_id}`")
    state = (
        "complete"
        if result["status"] == "completed"
        else "error"
        if result["status"] == "failed"
        else "running"
    )
    with st.status(
        f"Optimization {result['status']} — {result['progress_percentage']}%",
        state=state,
        expanded=result["status"] in {"running", "failed"},
    ):
        st.progress(result["progress_percentage"] / 100)
        if result["best_config"]:
            st.write("Best configuration so far")
            st.json(result["best_config"])
        if result["status"] == "failed":
            st.error(result["error"] or "Optimization failed without an error message.")

    history = result["trial_history"]
    if history:
        history_frame = pd.DataFrame(history)
        history_frame["best_so_far"] = history_frame["objective_score"].cummin()
        convergence = go.Figure()
        convergence.add_trace(
            go.Scatter(
                x=history_frame["trial_number"],
                y=history_frame["objective_score"],
                mode="lines+markers",
                name="Trial CV RMSE",
            )
        )
        convergence.add_trace(
            go.Scatter(
                x=history_frame["trial_number"],
                y=history_frame["best_so_far"],
                mode="lines",
                name="Best so far",
            )
        )
        convergence.update_layout(
            title="Optimization convergence",
            xaxis_title="Trial",
            yaxis_title="Cross-validated RMSE",
        )
        st.plotly_chart(convergence, width="stretch")
        importance = trial_parameter_importance(history)
        if not importance.empty:
            st.subheader("Parameter importance (exploratory)")
            st.caption(
                "Estimated from trial history; numeric parameters use absolute "
                "Spearman correlation and categorical parameters use between-group variance."
            )
            st.plotly_chart(
                px.bar(
                    importance,
                    x="importance",
                    y="parameter",
                    orientation="h",
                    title="Parameter relationship to objective score",
                ),
                width="stretch",
            )
        csv_bytes = history_frame.drop(columns="best_so_far").to_csv(index=False).encode()
        st.download_button(
            "Download trial history CSV",
            csv_bytes,
            file_name=f"{job_id}_trials.csv",
            mime="text/csv",
            key=f"trial_csv_{job_id}",
        )

    if result["status"] == "completed":
        job_result = result["result"]
        st.success(f"Completed: {job_result['algorithm']} · {job_result['optimizer']}")
        st.json(job_result["metrics"])
        config = {
            "algorithm": job_result["algorithm"],
            "optimizer": job_result["optimizer"],
            "best_params": job_result["best_params"],
            "metrics": job_result["metrics"],
            "artifact": job_result["artifact"],
        }
        st.download_button(
            "Download best configuration JSON",
            json.dumps(config, indent=2),
            file_name=f"{job_id}_best_config.json",
            mime="application/json",
            key=f"config_json_{job_id}",
        )


with optimization_tab:
    st.subheader("Long-running hyperparameter optimization")
    st.write(
        "Optimization runs as a backend job. This tab polls its status in a "
        "Streamlit fragment, so the rest of the dashboard remains responsive."
    )
    if st.button("Start optimization", type="primary"):
        accepted = api_request(
            "POST",
            "/optimize",
            timeout=15.0,
            json={
                "algorithm": algorithm,
                "optimizer": optimizer,
                "language": language,
                "include_prior_grades": include_prior_grades,
                "n_trials": n_trials,
                "cv_folds": cv_folds,
                "test_size": test_size,
                "random_state": random_state,
                "search_bounds": search_bounds,
            },
        )
        if accepted:
            st.session_state["optimization_job_id"] = accepted["job_id"]
    render_job_progress()

with predictor_tab:
    st.subheader("Predict final grade G3")
    st.caption(
        "Inputs are initialized from a real dataset record; edit them and submit "
        "to predict with the latest saved pipeline."
    )
    prediction_features = data.drop(columns=["G3"]).copy()
    defaults = prediction_features.iloc[0]
    with st.form("grade_prediction_form"):
        input_columns = st.columns(3)
        feature_values: dict[str, Any] = {}
        for index, feature in enumerate(prediction_features.columns):
            column = input_columns[index % len(input_columns)]
            series = prediction_features[feature]
            with column:
                if pd.api.types.is_numeric_dtype(series):
                    numeric_values = pd.to_numeric(series, errors="coerce").dropna()
                    lower = float(numeric_values.min())
                    upper = float(numeric_values.max())
                    default = float(defaults[feature])
                    feature_values[feature] = st.number_input(
                        feature,
                        min_value=lower,
                        max_value=upper,
                        value=min(max(default, lower), upper),
                        step=1.0 if float(default).is_integer() else 0.1,
                        key=f"predict_{feature}",
                    )
                else:
                    options = sorted(series.dropna().astype(str).unique())
                    selected = str(defaults[feature])
                    feature_values[feature] = st.selectbox(
                        feature,
                        options,
                        index=options.index(selected) if selected in options else 0,
                        key=f"predict_{feature}",
                    )
        submitted = st.form_submit_button("Predict G3", type="primary")
    if submitted:
        prediction = api_request(
            "POST",
            "/predict",
            json={"rows": [feature_values]},
        )
        if prediction:
            st.metric("Predicted final grade (G3)", f"{prediction['predictions'][0]:.2f}")

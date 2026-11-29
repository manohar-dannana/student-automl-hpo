from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from backend import jobs
from backend.schemas import (
    JobResponse,
    OptimizationAccepted,
    OptimizationRequest,
    PredictionRequest,
    PredictionResponse,
    SelectionRequest,
    SelectionResponse,
)
from src.data import default_student_data_path
from src.optimization import optimize_selected_algorithm
from src.selection import select_algorithm

logger = logging.getLogger(__name__)
ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
app = FastAPI(title="Student AutoML API", version="1.0.0")
API_PREFIX = "/api/v1"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(f"{API_PREFIX}/select", response_model=SelectionResponse)
def select(request: SelectionRequest) -> SelectionResponse:
    data_path = default_student_data_path(request.language)
    selected, scores, explanation = select_algorithm(
        data_path,
        task=request.task,
        language=request.language,
        include_prior_grades=request.include_prior_grades,
        pass_mark=request.pass_mark,
        folds=request.folds,
        random_state=request.random_state,
    )
    return SelectionResponse(
        selected_algorithm=selected,
        scores=scores.to_dict(orient="records"),
        explanation=explanation,
    )


def run_optimization_job(job_id: str, request: OptimizationRequest) -> None:
    jobs.update_job(job_id, "running")
    try:
        data_path = default_student_data_path(request.language)
        algorithm = request.algorithm
        if algorithm is None:
            algorithm, _, _ = select_algorithm(
                data_path,
                task="regression",
                language=request.language,
                include_prior_grades=request.include_prior_grades,
                folds=request.cv_folds,
                random_state=request.random_state,
            )

        artifact_name = f"{job_id}.joblib"
        def on_trial(trial: dict[str, Any]) -> None:
            jobs.record_trial(job_id, trial, request.n_trials)

        best_params, metrics, history = optimize_selected_algorithm(
            data_path,
            algorithm,
            language=request.language,
            include_prior_grades=request.include_prior_grades,
            n_trials=request.n_trials,
            cv_folds=request.cv_folds,
            test_size=request.test_size,
            random_state=request.random_state,
            optimizer=request.optimizer,
            search_bounds=request.search_bounds,
            artifact_path=ARTIFACT_DIR / artifact_name,
            progress_callback=on_trial,
        )
        result: dict[str, Any] = {
            "algorithm": algorithm,
            "optimizer": request.optimizer,
            "best_params": best_params,
            "metrics": metrics,
            "history": history,
            "artifact": artifact_name,
        }
        jobs.update_job(job_id, "completed", result=result, metrics=metrics)
    except Exception as exc:
        logger.exception("Optimization job %s failed", job_id)
        jobs.update_job(job_id, "failed", error=str(exc))


@app.post(
    f"{API_PREFIX}/optimize",
    response_model=OptimizationAccepted,
    status_code=202,
)
def optimize(
    request: OptimizationRequest,
    background_tasks: BackgroundTasks,
) -> OptimizationAccepted:
    job_id = jobs.create_job()
    background_tasks.add_task(run_optimization_job, job_id, request)
    return OptimizationAccepted(job_id=job_id)


@app.get(f"{API_PREFIX}/jobs/{{job_id}}", response_model=JobResponse)
def read_job(job_id: str) -> JobResponse:
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResponse(**job)


@app.post(f"{API_PREFIX}/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    artifact_dir = ARTIFACT_DIR.resolve()
    if request.artifact is None:
        saved_models = list(artifact_dir.glob("*.joblib"))
        if not saved_models:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No saved model is available. Run an optimization job first; "
                    "Render's local filesystem may be cleared after a restart."
                ),
            )
        model_path = max(saved_models, key=lambda path: path.stat().st_mtime).resolve()
    else:
        model_path = (artifact_dir / request.artifact).resolve()
        if model_path.parent != artifact_dir or model_path.suffix != ".joblib":
            raise HTTPException(status_code=400, detail="Invalid model artifact name")
    if not model_path.is_file():
        raise HTTPException(
            status_code=400,
            detail=(
                "The requested model artifact is unavailable. Run an optimization "
                "job first; Render's local filesystem may be cleared after a restart."
            ),
        )

    model = joblib.load(model_path)
    try:
        predictions = model.predict(pd.DataFrame(request.rows))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(predictions=[float(value) for value in predictions])

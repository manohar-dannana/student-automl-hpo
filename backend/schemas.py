from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Task = Literal["regression", "classification"]
Regressor = Literal[
    "Linear Regression",
    "Random Forest",
    "SVR",
    "XGBoost",
    "LightGBM",
]


class SelectionRequest(BaseModel):
    task: Task = "regression"
    language: Literal["math", "portuguese"] = "portuguese"
    include_prior_grades: bool = True
    pass_mark: int = Field(default=10, ge=0, le=20)
    folds: int = Field(default=5, ge=2, le=20)
    random_state: int = 42


class SelectionResponse(BaseModel):
    selected_algorithm: str
    scores: list[dict[str, Any]]
    explanation: str


class OptimizationRequest(BaseModel):
    algorithm: Regressor | None = None
    optimizer: Literal[
        "optuna_tpe", "random_search", "genetic_algorithm"
    ] = "optuna_tpe"
    language: Literal["math", "portuguese"] = "portuguese"
    include_prior_grades: bool = True
    n_trials: int = Field(default=30, ge=1, le=300)
    cv_folds: int = Field(default=3, ge=3, le=10)
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_state: int = 42
    search_bounds: dict[str, list[Any]] = Field(default_factory=dict)


class OptimizationAccepted(BaseModel):
    job_id: str
    status: Literal["queued"] = "queued"


class JobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_percentage: int = Field(ge=0, le=100)
    best_config: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    trial_history: list[dict[str, Any]] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None


class PredictionRequest(BaseModel):
    artifact: str | None = Field(default=None, min_length=1)
    rows: list[dict[str, Any]] = Field(min_length=1)


class PredictionResponse(BaseModel):
    predictions: list[float]

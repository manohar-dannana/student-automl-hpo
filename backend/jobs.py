from __future__ import annotations

from math import floor
from threading import Lock
from typing import Any, Literal
from uuid import uuid4

JobStatus = Literal["queued", "running", "completed", "failed"]

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = Lock()


def create_job() -> str:
    job_id = uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress_percentage": 0,
            "best_config": None,
            "metrics": None,
            "trial_history": [],
            "result": None,
            "error": None,
        }
    return job_id


def update_job(
        job_id: str,
        status: JobStatus,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        metrics: dict[str, Any] | None = None,
) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job: {job_id}")
        job.update(status=status, result=result, error=error)
        if metrics is not None:
            job["metrics"] = metrics
        if status == "completed":
            job["progress_percentage"] = 100


def get_job(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        snapshot = job.copy()
        snapshot["trial_history"] = list(job["trial_history"])
        return snapshot


def record_trial(job_id: str, trial: dict[str, Any], total_trials: int) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job: {job_id}")
        job["trial_history"].append(trial)
        best_so_far = min(
            job["trial_history"], key=lambda item: item["objective_score"]
        )
        job["best_config"] = best_so_far["params"]
        job["progress_percentage"] = floor(
            100 * len(job["trial_history"]) / total_trials
        )


def update_job_progress(
    job_id: str,
    progress_percentage: int,
    *,
    best_config: dict[str, Any] | None = None,
) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job: {job_id}")
        job["progress_percentage"] = max(
            job["progress_percentage"], min(100, progress_percentage)
        )
        if best_config is not None:
            job["best_config"] = best_config

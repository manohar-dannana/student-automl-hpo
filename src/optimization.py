from __future__ import annotations

import argparse
import json
import random
from threading import Lock
import time
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import optuna
import pandas as pd
import joblib
from optuna.samplers import RandomSampler, TPESampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import (
    default_student_data_path,
    load_student_data,
    make_regression_data,
)
from .selection import select_algorithm

Task = Literal["regression"]
Optimizer = Literal["optuna_tpe", "random_search", "genetic_algorithm"]
_DEAP_CREATOR_LOCK = Lock()


def _search_space(
        algorithm: str,
        bounds: dict[str, Sequence[Any]] | None = None,
) -> dict[str, tuple[Any, ...]]:
    if algorithm == "XGBoost":
        space: dict[str, tuple[Any, ...]] = {
            "n_estimators": ("int", 100, 1000),
            "max_depth": ("int", 3, 12),
            "learning_rate": ("float", 0.01, 0.30),
            "subsample": ("float", 0.5, 1.0),
            "colsample_bytree": ("float", 0.5, 1.0),
            "min_child_weight": ("int", 1, 10),
            "gamma": ("float", 0.0, 5.0),
            "reg_alpha": ("float", 0.0, 10.0),
            "reg_lambda": ("float", 0.0, 10.0),
        }
    elif algorithm == "LightGBM":
        space = {
            "n_estimators": ("int", 100, 1000),
            "learning_rate": ("float", 0.01, 0.30),
            "num_leaves": ("int", 10, 100),
            "max_depth": ("int", 3, 12),
            "subsample": ("float", 0.5, 1.0),
            "colsample_bytree": ("float", 0.5, 1.0),
            "reg_alpha": ("float", 0.0, 10.0),
            "reg_lambda": ("float", 0.0, 10.0),
        }
    elif algorithm == "Random Forest":
        space = {
            "n_estimators": ("int", 100, 1000),
            "max_depth": ("int", 3, 30),
            "min_samples_split": ("int", 2, 20),
            "min_samples_leaf": ("int", 1, 10),
            "max_features": ("category", ["sqrt", "log2", 1.0]),
        }
    elif algorithm == "SVR":
        space = {
            "C": ("log", 0.1, 100.0),
            "epsilon": ("float", 0.01, 1.0),
            "gamma": ("log", 1e-4, 1.0),
        }
    elif algorithm == "Linear Regression":
        space = {}
    else:
        raise ValueError(f"Optimization is not implemented for {algorithm!r}")

    for name, requested in (bounds or {}).items():
        if name not in space:
            raise ValueError(
                f"Parameter {name!r} is not tunable for {algorithm!r}"
            )
        current = space[name]
        if current[0] == "category":
            if not requested:
                raise ValueError(f"Categorical bounds for {name} cannot be empty")
            space[name] = ("category", list(requested))
            continue
        if len(requested) != 2:
            raise ValueError(f"Bounds for {name} must be [minimum, maximum]")
        lower, upper = requested
        if lower >= upper:
            raise ValueError(f"Lower bound for {name} must be less than upper bound")
        if current[0] == "int" and (
                not isinstance(lower, int) or not isinstance(upper, int)
        ):
            raise ValueError(f"Bounds for integer parameter {name} must be integers")
        if current[0] == "log" and lower <= 0:
            raise ValueError(f"Bounds for log-scale parameter {name} must be positive")
        space[name] = (*current[:1], lower, upper)
    return space


def _decode_genes(
        genes: Sequence[float],
        space: dict[str, tuple[Any, ...]],
) -> dict[str, Any]:
    parameters: dict[str, Any] = {}
    for gene, (name, specification) in zip(genes, space.items()):
        kind = specification[0]
        if kind == "category":
            choices = specification[1]
            parameters[name] = choices[min(int(gene * len(choices)), len(choices) - 1)]
        else:
            lower, upper = specification[1:]
            if kind == "int":
                parameters[name] = round(lower + gene * (upper - lower))
            elif kind == "log":
                parameters[name] = float(
                    np.exp(np.log(lower) + gene * (np.log(upper) - np.log(lower)))
                )
            else:
                parameters[name] = float(lower + gene * (upper - lower))
    return parameters


def _genetic_search(
        space: dict[str, tuple[Any, ...]],
        objective: Any,
        n_trials: int,
        random_state: int,
) -> tuple[dict[str, Any], float, int]:
    from deap import base, creator, tools

    with _DEAP_CREATOR_LOCK:
        if not hasattr(creator, "StudentAutoMLFitnessMin"):
            creator.create("StudentAutoMLFitnessMin", base.Fitness, weights=(-1.0,))
        if not hasattr(creator, "StudentAutoMLIndividual"):
            creator.create(
                "StudentAutoMLIndividual",
                list,
                fitness=creator.StudentAutoMLFitnessMin,
            )

    rng = random.Random(random_state)
    population_size = min(10, n_trials)
    population = [
        creator.StudentAutoMLIndividual(
            rng.random() for _ in range(len(space))
        )
        for _ in range(population_size)
    ]
    hall_of_fame = tools.HallOfFame(1)
    evaluations = 0

    def evaluate(individual: Any) -> None:
        nonlocal evaluations
        parameters = _decode_genes(individual, space)
        individual.fitness.values = (objective(parameters),)
        evaluations += 1
        hall_of_fame.update([individual])

    for individual in population:
        if evaluations >= n_trials:
            break
        evaluate(individual)

    while evaluations < n_trials:
        next_population = []
        while evaluations < n_trials and len(next_population) < population_size:
            tournament = rng.sample(population, min(3, len(population)))
            parent_a, parent_b = sorted(
                tournament, key=lambda member: member.fitness.values[0]
            )[:2]
            child = creator.StudentAutoMLIndividual(parent_a)
            if len(space) > 0 and rng.random() < 0.7:
                alpha = rng.uniform(-0.25, 1.25)
                child = creator.StudentAutoMLIndividual(
                    min(1.0, max(0.0, alpha * left + (1 - alpha) * right))
                    for left, right in zip(parent_a, parent_b)
                )
            if len(space) > 0 and rng.random() < 0.3:
                gene_index = rng.randrange(len(space))
                child[gene_index] = min(
                    1.0, max(0.0, child[gene_index] + rng.gauss(0, 0.15))
                )
            del child.fitness.values
            evaluate(child)
            next_population.append(child)
        population = next_population

    best_individual = hall_of_fame[0]
    best_parameters = _decode_genes(best_individual, space)
    return best_parameters, float(best_individual.fitness.values[0]), evaluations


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns
    numerical = X.select_dtypes(include=[np.number]).columns
    return ColumnTransformer(
        [
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
            (
                "numerical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numerical,
            ),
        ]
    )


def suggest_parameters(
        trial: optuna.Trial,
        space: dict[str, tuple[Any, ...]],
) -> dict[str, Any]:
    """Suggest tunable model parameters from the configured search space."""
    parameters: dict[str, Any] = {}
    for name, specification in space.items():
        kind = specification[0]
        if kind == "category":
            parameters[name] = trial.suggest_categorical(name, specification[1])
        elif kind == "int":
            parameters[name] = trial.suggest_int(
                name, int(specification[1]), int(specification[2])
            )
        else:
            parameters[name] = trial.suggest_float(
                name,
                float(specification[1]),
                float(specification[2]),
                log=kind == "log",
            )
    return parameters


def make_estimator(
        algorithm: str,
        parameters: dict[str, Any],
        random_state: int = 42,
) -> Any:
    if algorithm == "XGBoost":
        from xgboost import XGBRegressor

        configured = {
            "objective": "reg:squarederror",
            "random_state": random_state,
            "n_jobs": -1,
            **parameters,
        }
        return XGBRegressor(**configured)
    if algorithm == "LightGBM":
        from lightgbm import LGBMRegressor

        configured = {
            "objective": "regression",
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": -1,
            **parameters,
        }
        return LGBMRegressor(**configured)
    if algorithm == "Random Forest":
        configured = {"random_state": random_state, "n_jobs": -1, **parameters}
        return RandomForestRegressor(**configured)
    if algorithm == "SVR":
        from sklearn.svm import SVR

        return SVR(**parameters)
    if algorithm == "Linear Regression":
        return LinearRegression(**parameters)
    raise ValueError(f"Optimization is not implemented for {algorithm!r}")


def optimize_selected_algorithm(
        data_path: str | Path,
        algorithm: str,
        language: Literal["math", "portuguese"] = "portuguese",
        include_prior_grades: bool = True,
        n_trials: int = 30,
        cv_folds: int = 3,
        test_size: float = 0.2,
        random_state: int = 42,
        optimizer: Optimizer = "optuna_tpe",
        search_bounds: dict[str, Sequence[Any]] | None = None,
        artifact_path: str | Path = Path("artifacts/best_model.joblib"),
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, float | int], list[dict[str, Any]]]:
    """Optimize one selected regressor and evaluate it on a held-out split."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if not 3 <= cv_folds <= 10:
        raise ValueError("cv_folds must be between 3 and 10")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be greater than 0 and less than 1")
    optimizer_aliases = {
        "tpe": "optuna_tpe",
        "random": "random_search",
        "genetic": "genetic_algorithm",
    }
    optimizer = optimizer_aliases.get(optimizer, optimizer)
    if optimizer not in {"optuna_tpe", "random_search", "genetic_algorithm"}:
        raise ValueError(f"Unsupported optimizer: {optimizer!r}")
    space = _search_space(algorithm, search_bounds)

    data = load_student_data(data_path, language)
    X, y = make_regression_data(data, include_prior_grades)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    preprocessor = build_preprocessor(X_train)
    splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    history: list[dict[str, Any]] = []

    def evaluate(parameters: dict[str, Any]) -> float:
        model = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", make_estimator(algorithm, parameters, random_state)),
            ]
        )
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=splitter,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        objective_score = float(-scores.mean())
        trial_record = {
            "trial_number": len(history) + 1,
            "params": parameters.copy(),
            "objective_score": objective_score,
        }
        history.append(trial_record)
        if progress_callback is not None:
            progress_callback(trial_record)
        return objective_score

    started_at = time.perf_counter()
    if optimizer == "genetic_algorithm":
        best_parameters, best_objective, trial_count = _genetic_search(
            space, evaluate, n_trials, random_state
        )
    else:
        sampler = (
            TPESampler(seed=random_state)
            if optimizer == "optuna_tpe"
            else RandomSampler(seed=random_state)
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(
            lambda trial: evaluate(suggest_parameters(trial, space)),
            n_trials=n_trials,
            show_progress_bar=False,
        )
        best_parameters = study.best_params
        best_objective = float(study.best_value)
        trial_count = len(study.trials)
    optimization_time = time.perf_counter() - started_at

    best_model = Pipeline(
        [
            ("preprocessor", build_preprocessor(X_train)),
            ("model", make_estimator(algorithm, best_parameters, random_state)),
        ]
    )
    fit_started_at = time.perf_counter()
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)
    total_time = time.perf_counter() - fit_started_at + optimization_time
    model_path = Path(artifact_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    metrics: dict[str, float | int] = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "number_of_trials": trial_count,
        "optimization_time_seconds": float(optimization_time),
        "total_time_seconds": float(total_time),
        "best_objective_value": best_objective,
        "test_size": test_size,
    }
    return best_parameters, metrics, history


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune a Student Performance regression pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        help="Student dataset directory or CSV. Uses bundled data, then KaggleHub.",
    )
    parser.add_argument(
        "--language", choices=("math", "portuguese"), default="portuguese"
    )
    parser.add_argument(
        "--algorithm",
        choices=("Linear Regression", "Random Forest", "SVR", "XGBoost", "LightGBM"),
        help="Algorithm to tune; defaults to Layer 1 selection.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("optuna_tpe", "random_search", "genetic_algorithm"),
        default="optuna_tpe",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--include-prior-grades",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include G1 and G2 as features (use --no-include-prior-grades to omit).",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--search-bounds",
        type=json.loads,
        default={},
        metavar="JSON",
        help='JSON bounds, e.g. \'{"n_estimators":[100,500],"reg_alpha":[0,5]}\'',
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/best_model.joblib"),
        help="Path for the fitted model artifact.",
    )
    args = parser.parse_args()

    data_path = args.data_path or default_student_data_path(args.language)
    if args.algorithm:
        selected = args.algorithm
    else:
        selected, _, explanation = select_algorithm(
            data_path,
            task="regression",
            language=args.language,
            include_prior_grades=args.include_prior_grades,
            folds=args.cv_folds,
            random_state=args.random_state,
        )
        print(f"Layer 1 selected algorithm: {selected}")
        print(f"Selection reason: {explanation}")

    best_params, metrics, history = optimize_selected_algorithm(
        data_path,
        selected,
        language=args.language,
        include_prior_grades=args.include_prior_grades,
        n_trials=args.n_trials,
        cv_folds=args.cv_folds,
        test_size=args.test_size,
        random_state=args.random_state,
        optimizer=args.optimizer,
        search_bounds=args.search_bounds,
        artifact_path=args.artifact,
    )
    print("\nSTAGE 4: HYPERPARAMETER OPTIMIZATION")
    print(f"Algorithm: {selected}")
    print("\nBest configuration:")
    for name, value in best_params.items():
        print(f"  {name}: {value}")
    print("\nEvaluation:")
    for name, value in metrics.items():
        if isinstance(value, int):
            print(f"  {name}: {value}")
        else:
            print(f"  {name}: {value:.4f}")
    results_path = Path("artifacts/student_optimization_results.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"algorithm": selected, "optimizer": args.optimizer, **best_params, **metrics}]
    ).to_csv(results_path, index=False)
    history_path = Path("artifacts/student_trial_history.json")
    history_path.write_text(json.dumps(history, indent=2))
    print(f"Optimizer: {args.optimizer}")
    print(f"\nSaved model to {args.artifact}")
    print(f"Saved results to {results_path}")
    print(f"Saved trial history to {history_path}")


if __name__ == "__main__":
    main()

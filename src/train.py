from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

from src.evaluate import rmsle
from src.preprocessing import ID_COLUMN, TARGET_COLUMN, build_preprocessor, validate_training_frame


def split_training_frame(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    validate_training_frame(frame)
    X = frame.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = frame[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def _wrap_model(preprocessor: Pipeline, model: RegressorMixin) -> TransformedTargetRegressor:
    regressor = Pipeline(
        [("preprocessor", clone(preprocessor)), ("model", model)]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def build_candidate_models(
    X_train: pd.DataFrame,
    random_state: int = 42,
    n_jobs: int = 1,
) -> dict[str, TransformedTargetRegressor]:
    preprocessor = build_preprocessor(X_train)
    return {
        "linear_regression": _wrap_model(preprocessor, LinearRegression()),
        "lasso": _wrap_model(preprocessor, Lasso(alpha=0.001, max_iter=20_000)),
        "random_forest": _wrap_model(
            preprocessor,
            RandomForestRegressor(
                n_estimators=300,
                random_state=random_state,
                n_jobs=n_jobs,
            ),
        ),
        "gradient_boosting": _wrap_model(
            preprocessor,
            GradientBoostingRegressor(random_state=random_state),
        ),
    }


def candidate_parameter_grids() -> Mapping[str, dict[str, list[object]]]:
    return {
        "linear_regression": {},
        "lasso": {"regressor__model__alpha": [0.0001, 0.001, 0.01]},
        "random_forest": {
            "regressor__model__max_depth": [None, 20],
            "regressor__model__min_samples_leaf": [1, 2],
        },
        "gradient_boosting": {
            "regressor__model__n_estimators": [300, 500],
            "regressor__model__learning_rate": [0.03, 0.05],
            "regressor__model__max_depth": [2, 3],
        },
    }


def tune_models(
    models: Mapping[str, RegressorMixin],
    parameter_grids: Mapping[str, dict[str, list[object]]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = 1,
) -> tuple[dict[str, GridSearchCV], pd.DataFrame]:
    scorer = make_scorer(rmsle, greater_is_better=False)
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    searches: dict[str, GridSearchCV] = {}
    rows: list[dict[str, Any]] = []

    for name, model in models.items():
        search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grids[name],
            scoring=scorer,
            cv=folds,
            n_jobs=n_jobs,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        searches[name] = search
        best_index = search.best_index_
        rows.append(
            {
                "model": name,
                "cv_rmsle_mean": -float(search.best_score_),
                "cv_rmsle_std": float(search.cv_results_["std_test_score"][best_index]),
                "best_parameters": search.best_params_,
            }
        )

    comparison = pd.DataFrame(rows).sort_values("cv_rmsle_mean").reset_index(drop=True)
    return searches, comparison


def select_best_search(searches: Mapping[str, Any]) -> tuple[str, Any]:
    finite_searches = [
        item for item in searches.items() if np.isfinite(float(item[1].best_score_))
    ]
    if not finite_searches:
        raise ValueError("Cannot select a model: no finite best_score_ values were found")
    return max(finite_searches, key=lambda item: item[1].best_score_)

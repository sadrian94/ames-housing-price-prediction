from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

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
) -> dict[str, TransformedTargetRegressor]:
    preprocessor = build_preprocessor(X_train)
    return {
        "linear_regression": _wrap_model(preprocessor, LinearRegression()),
        "lasso": _wrap_model(preprocessor, Lasso(alpha=0.001, max_iter=20_000)),
        "random_forest": _wrap_model(
            preprocessor,
            RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1),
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

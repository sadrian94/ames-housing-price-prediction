from __future__ import annotations

import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from src.train import build_candidate_models, candidate_parameter_grids, split_training_frame


def test_split_training_frame_is_reproducible_and_excludes_identity(
    housing_frame: pd.DataFrame,
) -> None:
    first = split_training_frame(housing_frame)
    second = split_training_frame(housing_frame)
    X_train, X_holdout, y_train, y_holdout = first

    assert X_train.index.tolist() == second[0].index.tolist()
    assert len(X_train) == 32
    assert len(X_holdout) == 8
    assert len(y_train) == 32
    assert len(y_holdout) == 8
    assert "Id" not in X_train.columns
    assert "SalePrice" not in X_train.columns


def test_build_candidate_models_has_consistent_model_set(
    housing_frame: pd.DataFrame,
) -> None:
    X_train, _, _, _ = split_training_frame(housing_frame)
    models = build_candidate_models(X_train)

    assert set(models) == {"linear_regression", "lasso", "random_forest", "gradient_boosting"}
    assert all(isinstance(model, TransformedTargetRegressor) for model in models.values())


def test_parameter_grids_match_candidate_names() -> None:
    assert set(candidate_parameter_grids()) == {
        "linear_regression",
        "lasso",
        "random_forest",
        "gradient_boosting",
    }

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor

from src.train import (
    build_candidate_models,
    candidate_parameter_grids,
    select_best_search,
    split_training_frame,
    tune_models,
)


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


def test_candidate_models_default_to_single_process_and_allow_override(
    housing_frame: pd.DataFrame,
) -> None:
    X_train, _, _, _ = split_training_frame(housing_frame)

    default_forest = build_candidate_models(X_train)["random_forest"]
    parallel_forest = build_candidate_models(X_train, n_jobs=2)["random_forest"]

    assert default_forest.regressor.named_steps["model"].n_jobs == 1
    assert parallel_forest.regressor.named_steps["model"].n_jobs == 2


def test_parameter_grids_match_candidate_names() -> None:
    assert set(candidate_parameter_grids()) == {
        "linear_regression",
        "lasso",
        "random_forest",
        "gradient_boosting",
    }


def test_select_best_search_uses_highest_negative_rmsle_score() -> None:
    class Search:
        def __init__(self, score: float) -> None:
            self.best_score_ = score

    name, search = select_best_search({"worse": Search(-0.20), "better": Search(-0.10)})

    assert name == "better"
    assert search.best_score_ == -0.10


def test_select_best_search_ignores_nonfinite_scores() -> None:
    class Search:
        def __init__(self, score: float) -> None:
            self.best_score_ = score

    name, search = select_best_search(
        {"invalid": Search(float("nan")), "valid": Search(-0.10)}
    )

    assert name == "valid"
    assert search.best_score_ == -0.10


def test_select_best_search_rejects_all_nonfinite_scores() -> None:
    class Search:
        def __init__(self, score: float) -> None:
            self.best_score_ = score

    with pytest.raises(ValueError, match="no finite best_score_"):
        select_best_search(
            {"nan": Search(float("nan")), "infinite": Search(float("-inf"))}
        )


def test_tune_models_returns_sorted_comparison(housing_frame: pd.DataFrame) -> None:
    X_train, _, y_train, _ = split_training_frame(housing_frame)
    X_train = X_train[["OverallQual", "GrLivArea"]]
    models = {"dummy": DummyRegressor(strategy="mean")}
    searches, comparison = tune_models(models, {"dummy": {}}, X_train, y_train, n_splits=2)

    assert set(searches) == {"dummy"}
    assert searches["dummy"].n_jobs == 1
    assert comparison["model"].tolist() == ["dummy"]
    assert comparison.loc[0, "cv_rmsle_mean"] >= 0

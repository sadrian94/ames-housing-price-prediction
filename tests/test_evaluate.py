from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

import src
from src.evaluate import (
    build_error_analysis,
    evaluate_holdout,
    feature_importance_table,
    rmsle,
    summarize_group_errors,
)
from src.train import build_candidate_models, split_training_frame


def test_task_four_api_is_available_from_package_root() -> None:
    expected = {
        "rmsle",
        "tune_models",
        "select_best_search",
        "evaluate_holdout",
        "build_error_analysis",
        "feature_importance_table",
    }

    assert expected.issubset(vars(src))


def test_rmsle_matches_manual_calculation() -> None:
    actual = np.array([100_000.0, 200_000.0])
    predicted = np.array([110_000.0, 180_000.0])
    expected = np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2))

    assert rmsle(actual, predicted) == pytest.approx(expected)


def test_rmsle_clips_negative_predictions() -> None:
    assert np.isfinite(rmsle(np.array([100_000.0]), np.array([-10.0])))


def test_evaluate_holdout_reports_required_metrics() -> None:
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([100_000.0, 120_000.0, 140_000.0, 160_000.0])
    model = DummyRegressor(strategy="mean").fit(X, y)

    metrics = evaluate_holdout(model, X, y)

    assert set(metrics) == {"rmsle", "mae_dollars", "rmse_dollars", "r2"}
    assert metrics["mae_dollars"] > 0


def test_error_analysis_preserves_row_identity() -> None:
    X = pd.DataFrame({"Neighborhood": ["NAmes", "CollgCr"], "x": [1.0, 2.0]}, index=[7, 9])
    y = pd.Series([100_000.0, 150_000.0], index=[7, 9])
    model = DummyRegressor(strategy="mean").fit(X[["x"]], y)

    errors = build_error_analysis(model, X[["x"]], y, context=X[["Neighborhood"]])

    assert errors.index.tolist() == [7, 9]
    assert {"actual", "predicted", "residual", "absolute_error", "Neighborhood"}.issubset(errors)


def test_group_error_summary_reports_bias_mae_and_small_sample_status() -> None:
    errors = pd.DataFrame(
        {
            "Neighborhood": ["A", "A", "A", "B"],
            "residual": [100.0, -50.0, 0.0, 200.0],
            "absolute_error": [100.0, 50.0, 0.0, 200.0],
        }
    )

    summary = summarize_group_errors(errors, "Neighborhood", min_count=2).set_index(
        "Neighborhood"
    )

    assert summary.columns.tolist() == [
        "count",
        "mean_residual_dollars",
        "mae_dollars",
        "meets_min_count",
    ]
    assert summary.loc["A", "count"] == 3
    assert summary.loc["A", "mean_residual_dollars"] == pytest.approx(50.0 / 3.0)
    assert summary.loc["A", "mae_dollars"] == pytest.approx(50.0)
    assert bool(summary.loc["A", "meets_min_count"])
    assert not bool(summary.loc["B", "meets_min_count"])


def test_feature_importance_table_uses_fitted_pipeline_feature_names(
    housing_frame: pd.DataFrame,
) -> None:
    X_train, _, y_train, _ = split_training_frame(housing_frame)
    model = build_candidate_models(X_train)["linear_regression"].fit(X_train, y_train)

    importance = feature_importance_table(model, top_n=5)

    assert importance.columns.tolist() == ["feature", "importance", "absolute_importance"]
    assert len(importance) == 5
    assert importance["absolute_importance"].is_monotonic_decreasing

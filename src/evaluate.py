from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def rmsle(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    return float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2)))


def evaluate_holdout(
    model: RegressorMixin,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
) -> dict[str, float]:
    predictions = np.maximum(model.predict(X_holdout), 0.0)
    return {
        "rmsle": rmsle(y_holdout, predictions),
        "mae_dollars": float(mean_absolute_error(y_holdout, predictions)),
        "rmse_dollars": float(mean_squared_error(y_holdout, predictions) ** 0.5),
        "r2": float(r2_score(y_holdout, predictions)),
    }


def build_error_analysis(
    model: RegressorMixin,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    predicted = np.maximum(model.predict(X_holdout), 0.0)
    result = pd.DataFrame(
        {
            "actual": y_holdout,
            "predicted": predicted,
            "residual": y_holdout.to_numpy() - predicted,
            "absolute_error": np.abs(y_holdout.to_numpy() - predicted),
        },
        index=y_holdout.index,
    )
    result["price_band"] = pd.qcut(result["actual"], q=4, duplicates="drop")
    if context is not None:
        result = result.join(context)
    return result


def summarize_group_errors(
    error_analysis: pd.DataFrame,
    group_column: str,
    min_count: int = 10,
) -> pd.DataFrame:
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    required = {group_column, "residual", "absolute_error"}
    missing = sorted(required.difference(error_analysis.columns))
    if missing:
        raise ValueError(f"Missing group-error columns: {', '.join(missing)}")

    summary = (
        error_analysis.groupby(group_column, dropna=False)
        .agg(
            count=("residual", "size"),
            mean_residual_dollars=("residual", "mean"),
            mae_dollars=("absolute_error", "mean"),
        )
        .reset_index()
    )
    summary["meets_min_count"] = summary["count"] >= min_count
    return summary.sort_values(
        ["meets_min_count", "mae_dollars"],
        ascending=[False, False],
    ).reset_index(drop=True)


def feature_importance_table(fitted_model: Any, top_n: int = 20) -> pd.DataFrame:
    regressor = fitted_model.regressor_
    preprocessor = regressor.named_steps["preprocessor"].named_steps["columns"]
    estimator = regressor.named_steps["model"]
    names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.ravel(estimator.coef_)
    else:
        raise TypeError(f"{type(estimator).__name__} does not expose feature importance")

    result = pd.DataFrame({"feature": names, "importance": values})
    result["absolute_importance"] = result["importance"].abs()
    return result.sort_values("absolute_importance", ascending=False).head(top_n).reset_index(drop=True)

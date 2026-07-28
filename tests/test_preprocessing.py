import pandas as pd
import pytest
import numpy as np

from src.preprocessing import build_preprocessor, engineer_features, validate_training_frame


def test_validate_training_frame_accepts_expected_schema(housing_frame: pd.DataFrame) -> None:
    validate_training_frame(housing_frame)


def test_validate_training_frame_reports_missing_columns(housing_frame: pd.DataFrame) -> None:
    broken = housing_frame.drop(columns=["SalePrice", "GrLivArea"])

    with pytest.raises(ValueError, match="GrLivArea, SalePrice"):
        validate_training_frame(broken)


def test_validate_training_frame_rejects_nonpositive_target(housing_frame: pd.DataFrame) -> None:
    broken = housing_frame.copy()
    broken.loc[0, "SalePrice"] = 0

    with pytest.raises(ValueError, match="SalePrice must contain positive values"):
        validate_training_frame(broken)


def test_engineer_features_creates_expected_values(housing_frame: pd.DataFrame) -> None:
    raw = housing_frame.drop(columns=["Id", "SalePrice"])
    result = engineer_features(raw)

    assert result.loc[0, "BsmtFinSF"] == raw.loc[0, "BsmtFinSF1"] + raw.loc[0, "BsmtFinSF2"]
    assert result.loc[1, "TotalBath"] == 3.5
    assert result.loc[0, "AgeAtSale"] == 40
    assert result.loc[0, "Remodeled"] == 1
    assert result.loc[3, "TotalPorchSF"] == sum(
        raw.loc[3, column]
        for column in ["OpenPorchSF", "3SsnPorch", "EnclosedPorch", "ScreenPorch"]
    )
    assert "BsmtFinSF1" not in result.columns


def test_preprocessor_handles_missing_and_unseen_categories(housing_frame: pd.DataFrame) -> None:
    train = housing_frame.iloc[:30].drop(columns=["Id", "SalePrice"])
    holdout = housing_frame.iloc[30:].drop(columns=["Id", "SalePrice"]).copy()
    holdout.loc[30, "Neighborhood"] = "UnseenArea"
    holdout.loc[31, "LotArea"] = np.nan

    preprocessor = build_preprocessor(train)
    train_matrix = preprocessor.fit_transform(train)
    holdout_matrix = preprocessor.transform(holdout)

    assert train_matrix.shape[1] == holdout_matrix.shape[1]
    assert np.isfinite(train_matrix).all()
    assert np.isfinite(holdout_matrix).all()

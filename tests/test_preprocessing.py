import pandas as pd
import pytest

from src.preprocessing import validate_training_frame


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

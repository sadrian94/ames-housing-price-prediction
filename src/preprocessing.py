from __future__ import annotations

import pandas as pd

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"
ENGINEERING_INPUT_COLUMNS = (
    "BsmtFinSF1",
    "BsmtFinSF2",
    "FullBath",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
    "YrSold",
    "YearBuilt",
    "YearRemodAdd",
    "OpenPorchSF",
    "3SsnPorch",
    "EnclosedPorch",
    "ScreenPorch",
)
REQUIRED_MODEL_COLUMNS = ("OverallQual", "GrLivArea")


def validate_training_frame(frame: pd.DataFrame) -> None:
    required = {
        ID_COLUMN,
        TARGET_COLUMN,
        *ENGINEERING_INPUT_COLUMNS,
        *REQUIRED_MODEL_COLUMNS,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Training data must contain at least one row")
    if frame[TARGET_COLUMN].isna().any() or (frame[TARGET_COLUMN] <= 0).any():
        raise ValueError("SalePrice must contain positive values")

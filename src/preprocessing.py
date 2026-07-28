from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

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
DROP_AFTER_ENGINEERING = (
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
CATEGORICAL_CODE_COLUMNS = ("MSSubClass", "MoSold")
STRUCTURAL_ABSENCE_SENTINEL = "NotPresent"
MISSING_UNKNOWN_SENTINEL = "MissingUnknown"
STRUCTURAL_ABSENCE_COLUMNS = frozenset(
    {
        "Alley",
        "BsmtQual",
        "BsmtCond",
        "BsmtExposure",
        "BsmtFinType1",
        "BsmtFinType2",
        "FireplaceQu",
        "GarageType",
        "GarageFinish",
        "GarageQual",
        "GarageCond",
        "PoolQC",
        "Fence",
        "MiscFeature",
        "MasVnrType",
    }
)
ORDINAL_CATEGORIES = {
    "ExterQual": [MISSING_UNKNOWN_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "ExterCond": [MISSING_UNKNOWN_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtQual": [STRUCTURAL_ABSENCE_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond": [STRUCTURAL_ABSENCE_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "HeatingQC": [MISSING_UNKNOWN_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "KitchenQual": [MISSING_UNKNOWN_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "FireplaceQu": [STRUCTURAL_ABSENCE_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageQual": [STRUCTURAL_ABSENCE_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond": [STRUCTURAL_ABSENCE_SENTINEL, "Po", "Fa", "TA", "Gd", "Ex"],
    "PoolQC": [STRUCTURAL_ABSENCE_SENTINEL, "Fa", "TA", "Gd", "Ex"],
    "Fence": [STRUCTURAL_ABSENCE_SENTINEL, "MnWw", "GdWo", "MnPrv", "GdPrv"],
    "BsmtExposure": [STRUCTURAL_ABSENCE_SENTINEL, "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": [
        STRUCTURAL_ABSENCE_SENTINEL,
        "Unf",
        "LwQ",
        "Rec",
        "BLQ",
        "ALQ",
        "GLQ",
    ],
    "BsmtFinType2": [
        STRUCTURAL_ABSENCE_SENTINEL,
        "Unf",
        "LwQ",
        "Rec",
        "BLQ",
        "ALQ",
        "GLQ",
    ],
    "GarageFinish": [STRUCTURAL_ABSENCE_SENTINEL, "Unf", "RFn", "Fin"],
    "Functional": [
        MISSING_UNKNOWN_SENTINEL,
        "Sal",
        "Sev",
        "Maj2",
        "Maj1",
        "Mod",
        "Min2",
        "Min1",
        "Typ",
    ],
    "LandSlope": [MISSING_UNKNOWN_SENTINEL, "Sev", "Mod", "Gtl"],
}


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


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(ENGINEERING_INPUT_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing feature-engineering columns: {', '.join(missing)}")

    result = frame.copy()
    result["BsmtFinSF"] = result["BsmtFinSF1"] + result["BsmtFinSF2"]
    result["TotalBath"] = (
        result["FullBath"]
        + 0.5 * result["HalfBath"]
        + result["BsmtFullBath"]
        + 0.5 * result["BsmtHalfBath"]
    )
    result["AgeAtSale"] = result["YrSold"] - result["YearBuilt"]
    result["Remodeled"] = (result["YearRemodAdd"] != result["YearBuilt"]).astype("int8")
    result["TotalPorchSF"] = result[
        ["OpenPorchSF", "3SsnPorch", "EnclosedPorch", "ScreenPorch"]
    ].sum(axis=1)
    result = result.drop(columns=list(DROP_AFTER_ENGINEERING))
    for column in CATEGORICAL_CODE_COLUMNS:
        if column in result:
            result[column] = result[column].astype("string")
    return result


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: object = None) -> "HousingFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(X)


class CategoricalMissingValueFiller(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: object = None) -> "CategoricalMissingValueFiller":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        categorical_columns = result.select_dtypes(include=["object", "string", "category"])
        for column in categorical_columns:
            sentinel = (
                STRUCTURAL_ABSENCE_SENTINEL
                if column in STRUCTURAL_ABSENCE_COLUMNS
                else MISSING_UNKNOWN_SENTINEL
            )
            if isinstance(result[column].dtype, pd.CategoricalDtype):
                if sentinel not in result[column].cat.categories:
                    result[column] = result[column].cat.add_categories([sentinel])
            result[column] = result[column].fillna(sentinel)
        return result


class SentinelOneHotEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, sentinel: str) -> None:
        self.sentinel = sentinel

    def fit(self, X: pd.DataFrame, y: object = None) -> "SentinelOneHotEncoder":
        frame = pd.DataFrame(X).copy()
        sentinel_row = pd.DataFrame(
            [[self.sentinel] * frame.shape[1]],
            columns=frame.columns,
        )
        augmented = pd.concat([frame, sentinel_row], ignore_index=True)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            augmented
        )
        self.n_features_in_ = frame.shape[1]
        if all(isinstance(column, str) for column in frame.columns):
            self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.encoder_.transform(X)

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        return self.encoder_.get_feature_names_out(input_features)


def build_preprocessor(training_features: pd.DataFrame) -> Pipeline:
    engineered = engineer_features(training_features)
    ordinal_columns = [column for column in ORDINAL_CATEGORIES if column in engineered]
    nominal_columns = [
        column
        for column in engineered.select_dtypes(
            include=["object", "string", "category"]
        ).columns
        if column not in ordinal_columns
    ]
    nominal_absence_columns = [
        column for column in nominal_columns if column in STRUCTURAL_ABSENCE_COLUMNS
    ]
    nominal_missing_columns = [
        column for column in nominal_columns if column not in STRUCTURAL_ABSENCE_COLUMNS
    ]
    numeric_columns = [
        column for column in engineered.select_dtypes(include=["number", "bool"]).columns
    ]

    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    ordinal = Pipeline(
        [
            (
                "encoder",
                OrdinalEncoder(
                    categories=[ORDINAL_CATEGORIES[column] for column in ordinal_columns],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nominal_absence = Pipeline(
        [("encoder", SentinelOneHotEncoder(STRUCTURAL_ABSENCE_SENTINEL))]
    )
    nominal_missing = Pipeline(
        [("encoder", SentinelOneHotEncoder(MISSING_UNKNOWN_SENTINEL))]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric, numeric_columns),
            ("ordinal", ordinal, ordinal_columns),
            ("nominal_absence", nominal_absence, nominal_absence_columns),
            ("nominal_missing", nominal_missing, nominal_missing_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(
        [
            ("features", HousingFeatureEngineer()),
            ("categorical_missing", CategoricalMissingValueFiller()),
            ("columns", columns),
        ]
    )

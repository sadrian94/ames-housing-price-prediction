from __future__ import annotations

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
ORDINAL_CATEGORIES = {
    "ExterQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "ExterCond": ["Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtQual": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "HeatingQC": ["Po", "Fa", "TA", "Gd", "Ex"],
    "KitchenQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "FireplaceQu": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageQual": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "PoolQC": ["NA", "Fa", "TA", "Gd", "Ex"],
    "Fence": ["NA", "MnWw", "GdWo", "MnPrv", "GdPrv"],
    "BsmtExposure": ["NA", "No", "Mn", "Av", "Gd"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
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


def build_preprocessor(training_features: pd.DataFrame) -> Pipeline:
    engineered = engineer_features(training_features)
    ordinal_columns = [column for column in ORDINAL_CATEGORIES if column in engineered]
    nominal_columns = [
        column
        for column in engineered.select_dtypes(include=["object", "string"]).columns
        if column not in ordinal_columns
    ]
    numeric_columns = [
        column for column in engineered.select_dtypes(include=["number", "bool"]).columns
    ]

    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    ordinal = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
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
    nominal = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric, numeric_columns),
            ("ordinal", ordinal, ordinal_columns),
            ("nominal", nominal, nominal_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("features", HousingFeatureEngineer()), ("columns", columns)])

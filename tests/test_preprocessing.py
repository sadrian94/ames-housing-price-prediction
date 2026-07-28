import numpy as np
import pandas as pd
import pytest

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


def test_preprocessor_preserves_categorical_dtype_nominal_features(
    housing_frame: pd.DataFrame,
) -> None:
    train = housing_frame.iloc[:30].drop(columns=["Id", "SalePrice"]).copy()
    train["Neighborhood"] = pd.Categorical(
        train["Neighborhood"],
        categories=["NAmes", "CollgCr", "MissingUnknown"],
    )
    train.loc[train.index[0], "Neighborhood"] = None

    preprocessor = build_preprocessor(train)
    matrix = preprocessor.fit_transform(train)
    names = preprocessor.named_steps["columns"].get_feature_names_out().tolist()

    missing_feature = "nominal_missing__Neighborhood_MissingUnknown"
    assert missing_feature in names
    assert matrix[0, names.index(missing_feature)] == 1.0


def test_preprocessor_gives_missing_nominal_values_their_own_feature(
    housing_frame: pd.DataFrame,
) -> None:
    train = housing_frame.iloc[:30].drop(columns=["Id", "SalePrice"]).copy()
    holdout = train.iloc[[0]].copy()
    holdout.loc[0, "Neighborhood"] = None

    preprocessor = build_preprocessor(train)
    preprocessor.fit(train)
    matrix = preprocessor.transform(holdout)
    names = preprocessor.named_steps["columns"].get_feature_names_out().tolist()

    missing_feature = "nominal_missing__Neighborhood_MissingUnknown"
    assert missing_feature in names
    assert matrix[0, names.index(missing_feature)] == 1.0


def test_preprocessor_gives_missing_ordinal_values_a_distinct_code(
    housing_frame: pd.DataFrame,
) -> None:
    train = housing_frame.iloc[:30].drop(columns=["Id", "SalePrice"]).copy()
    holdout = train.iloc[[0]].copy()
    holdout.loc[0, "ExterQual"] = None

    preprocessor = build_preprocessor(train)
    preprocessor.fit(train)
    matrix = preprocessor.transform(holdout)
    columns = preprocessor.named_steps["columns"]
    names = columns.get_feature_names_out().tolist()
    ordinal_columns = columns.transformers_[1][2]
    ordinal_categories = columns.named_transformers_["ordinal"].named_steps[
        "encoder"
    ].categories_
    categories_by_column = dict(zip(ordinal_columns, ordinal_categories, strict=True))

    assert categories_by_column["ExterQual"][0] == "MissingUnknown"
    assert matrix[0, names.index("ordinal__ExterQual")] == 0.0


def test_preprocessor_preserves_documented_structural_absence(
    housing_frame: pd.DataFrame,
) -> None:
    train = housing_frame.iloc[:30].drop(columns=["Id", "SalePrice"]).copy()
    structural_nominal = {
        "Alley": "Pave",
        "GarageType": "Attchd",
        "MasVnrType": "BrkFace",
        "MiscFeature": "Shed",
    }
    structural_ordinal = {
        "BsmtCond": "TA",
        "BsmtExposure": "No",
        "BsmtFinType1": "Unf",
        "BsmtFinType2": "Unf",
        "FireplaceQu": "TA",
        "GarageFinish": "Unf",
        "GarageQual": "TA",
        "GarageCond": "TA",
        "PoolQC": "TA",
        "Fence": "MnPrv",
    }
    for column, present_value in {**structural_nominal, **structural_ordinal}.items():
        train[column] = present_value
    holdout = train.iloc[[0]].copy()
    for column in {**structural_nominal, **structural_ordinal}:
        holdout.loc[0, column] = None

    preprocessor = build_preprocessor(train)
    preprocessor.fit(train)
    matrix = preprocessor.transform(holdout)
    columns = preprocessor.named_steps["columns"]
    names = columns.get_feature_names_out().tolist()

    for column in structural_nominal:
        absence_feature = f"nominal_absence__{column}_NotPresent"
        assert absence_feature in names
        assert matrix[0, names.index(absence_feature)] == 1.0

    ordinal_columns = columns.transformers_[1][2]
    ordinal_categories = columns.named_transformers_["ordinal"].named_steps[
        "encoder"
    ].categories_
    categories_by_column = dict(zip(ordinal_columns, ordinal_categories, strict=True))
    for column in {"BsmtQual", *structural_ordinal}:
        ordinal_feature = f"ordinal__{column}"
        assert ordinal_feature in names
        assert categories_by_column[column][0] == "NotPresent"
        assert matrix[0, names.index(ordinal_feature)] == 0.0

# D502 Portfolio Enrichment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a recruiter-first, technically credible Ames Housing portfolio repository with a leakage-safe modeling pipeline, a rewritten notebook, traceable results, and reproducible documentation.

**Architecture:** Keep the original WGU submission outside the public repository. Put reusable feature engineering, preprocessing, candidate construction, tuning, evaluation, and interpretation in small `src/` modules; use the notebook as the English analytical narrative that calls those interfaces and writes traceable report artifacts.

**Tech Stack:** Python 3.11.15, NumPy 2.1.3, pandas 2.2.3, SciPy 1.14.1, scikit-learn 1.5.2, Matplotlib 3.9.2, Seaborn 0.13.2, JupyterLab 4.2.5, nbformat 5.10.4, nbclient 0.10.0, pytest 8.3.3.

## Global Constraints

- All public prose, notebook narrative, and chart labels must be in English.
- Keep the original capstone notebook and WGU assessment materials outside this repository.
- Do not commit `train.csv`, `test.csv`, `sample_submission.csv`, or `submission.csv`; document acquisition and local placement instead.
- Split raw labeled data before fitting imputers, encoders, scalers, feature selectors, or models.
- Use five-fold cross-validation within the training partition and evaluate the holdout partition once after model selection.
- Use cross-validated RMSLE as the primary model-selection metric; report holdout MAE and RMSE in dollars and holdout R².
- Use `random_state=42` for the split, cross-validation, and stochastic estimators.
- Every primary README metric must be traceable to an executed notebook output and a committed report artifact.
- Phase one includes a repository and notebook only; do not add a web demo, API, cloud deployment, or large CI/MLOps system.
- Use small, high-value tests for data contracts, transformation consistency, unseen categories, missing values, metric correctness, and holdout separation.

## File Map

- `.gitignore`: Ignore environments, notebook checkpoints, IDE files, caches, model binaries, and local CSV data.
- `LICENSE`: MIT license for the portfolio code, copyright `sadrian94`.
- `requirements.txt`: Exact Python dependency versions used for reproduction.
- `data/README.md`: Dataset source, expected files, dimensions, download, placement, and redistribution boundary.
- `src/__init__.py`: Expose stable public interfaces used by the notebook.
- `src/preprocessing.py`: Validate the raw frame, create portfolio features, and build the fitted-only-on-training preprocessing pipeline.
- `src/train.py`: Split data, create candidate estimator pipelines, define tuning grids, and select the winning fitted search.
- `src/evaluate.py`: Compute RMSLE and holdout metrics, create error tables, and extract model importance.
- `tests/conftest.py`: Create deterministic synthetic Ames-like frames shared across tests.
- `tests/test_preprocessing.py`: Protect data validation, feature engineering, missing-value handling, unseen-category behavior, and output alignment.
- `tests/test_train.py`: Protect split boundaries, model construction, and selection behavior.
- `tests/test_evaluate.py`: Protect metric math, error analysis, and importance extraction.
- `notebooks/housing_price_analysis.ipynb`: English end-to-end analytical narrative.
- `reports/model_comparison.csv`: Cross-validation results emitted by the executed notebook.
- `reports/holdout_metrics.json`: One-time holdout metrics emitted by the executed notebook.
- `reports/error_analysis.csv`: Row-level holdout error evidence emitted by the executed notebook.
- `reports/figures/*.png`: Selected high-signal figures used by the README.
- `README.md`: Three-depth hiring-team entry point with reproducible commands and traceable claims.

---

### Task 1: Repository foundation and raw-data contract

**Files:**
- Create: `.gitignore`
- Create: `LICENSE`
- Create: `requirements.txt`
- Create: `data/README.md`
- Create: `src/__init__.py`
- Create: `src/preprocessing.py`
- Create: `tests/conftest.py`
- Create: `tests/test_preprocessing.py`

**Interfaces:**
- Consumes: Locally placed `data/train.csv` with 1,460 rows and 81 columns, including `Id` and `SalePrice`.
- Produces: `validate_training_frame(frame: pandas.DataFrame) -> None`, `TARGET_COLUMN`, `ID_COLUMN`, and `ENGINEERING_INPUT_COLUMNS`.

- [ ] **Step 1: Create the reproducible environment files**

Write `requirements.txt` exactly as:

```text
numpy==2.1.3
pandas==2.2.3
scipy==1.14.1
scikit-learn==1.5.2
matplotlib==3.9.2
seaborn==0.13.2
jupyterlab==4.2.5
nbformat==5.10.4
nbclient==0.10.0
pytest==8.3.3
```

Write `.gitignore` with:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.idea/
.vscode/
data/*
!data/README.md
artifacts/
*.joblib
*.pkl
```

Use the standard MIT license text in `LICENSE` with `Copyright (c) 2026 sadrian94`.

- [ ] **Step 2: Document the data boundary**

Create `data/README.md` stating that this project uses the Kaggle House Prices competition files derived from the Ames Housing dataset. Document these expected local files and verified shapes:

```text
train.csv              1,460 rows × 81 columns; includes SalePrice
test.csv               1,459 rows × 80 columns; excludes SalePrice
data_description.txt   field definitions supplied with the competition
```

Link to `https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data`, instruct the user to place downloaded files in `data/`, and state that raw competition data is intentionally not redistributed by this repository.

- [ ] **Step 3: Create the shared synthetic fixture**

Create `tests/conftest.py` with a deterministic fixture containing all feature-engineering inputs and representative numeric, ordinal, and nominal columns:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def housing_frame() -> pd.DataFrame:
    rows = 40
    index = np.arange(rows)
    return pd.DataFrame(
        {
            "Id": index + 1,
            "SalePrice": 120_000 + index * 2_500,
            "BsmtFinSF1": 400 + index,
            "BsmtFinSF2": index % 25,
            "FullBath": 1 + index % 2,
            "HalfBath": index % 2,
            "BsmtFullBath": index % 2,
            "BsmtHalfBath": 0,
            "YrSold": 2010,
            "YearBuilt": 1970 + index,
            "YearRemodAdd": 1980 + index,
            "OpenPorchSF": 20 + index,
            "3SsnPorch": 0,
            "EnclosedPorch": index % 10,
            "ScreenPorch": index % 5,
            "OverallQual": 4 + index % 6,
            "GrLivArea": 900 + index * 20,
            "LotArea": 6_000 + index * 100,
            "MSSubClass": 20 + 10 * (index % 3),
            "MoSold": 1 + index % 12,
            "Neighborhood": np.where(index % 2 == 0, "NAmes", "CollgCr"),
            "ExterQual": np.where(index % 3 == 0, "Gd", "TA"),
            "BsmtQual": np.where(index % 5 == 0, None, "TA"),
            "Functional": "Typ",
        }
    )
```

- [ ] **Step 4: Write failing raw-data contract tests**

Create `tests/test_preprocessing.py`:

```python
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
```

- [ ] **Step 5: Run the contract tests and confirm the expected failure**

Run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/test_preprocessing.py -v
```

Expected: collection fails because `src.preprocessing` does not yet expose `validate_training_frame`.

- [ ] **Step 6: Implement the minimal raw-data contract**

Create `src/preprocessing.py` with:

```python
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
```

Create `src/__init__.py`:

```python
from src.preprocessing import ID_COLUMN, TARGET_COLUMN, validate_training_frame

__all__ = ["ID_COLUMN", "TARGET_COLUMN", "validate_training_frame"]
```

- [ ] **Step 7: Run the contract tests**

Run: `.venv\Scripts\python -m pytest tests/test_preprocessing.py -v`

Expected: 3 passed.

- [ ] **Step 8: Commit the foundation**

```powershell
git -c "safe.directory=$((Get-Location).Path)" add .gitignore LICENSE requirements.txt data/README.md src tests
git -c "safe.directory=$((Get-Location).Path)" commit -m "chore: establish reproducible project foundation"
```

---

### Task 2: Leakage-safe feature and preprocessing pipeline

**Files:**
- Modify: `src/preprocessing.py`
- Modify: `src/__init__.py`
- Modify: `tests/test_preprocessing.py`

**Interfaces:**
- Consumes: A raw feature frame after `SalePrice` and `Id` have been removed.
- Produces: `HousingFeatureEngineer`, `engineer_features(frame: pandas.DataFrame) -> pandas.DataFrame`, and `build_preprocessor(training_features: pandas.DataFrame) -> sklearn.pipeline.Pipeline`.

- [ ] **Step 1: Add failing feature-engineering tests**

Append to `tests/test_preprocessing.py`:

```python
import numpy as np

from src.preprocessing import build_preprocessor, engineer_features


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
```

- [ ] **Step 2: Run the new tests and verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_preprocessing.py -v`

Expected: import failure for `build_preprocessor` and `engineer_features`.

- [ ] **Step 3: Implement deterministic feature engineering**

Add these constants and functions to `src/preprocessing.py`:

```python
from sklearn.base import BaseEstimator, TransformerMixin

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
```

- [ ] **Step 4: Implement the training-fitted preprocessing pipeline**

Add to `src/preprocessing.py`:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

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
```

- [ ] **Step 5: Run preprocessing tests**

Run: `.venv\Scripts\python -m pytest tests/test_preprocessing.py -v`

Expected: 5 passed.

- [ ] **Step 6: Export the public preprocessing interfaces and commit**

Update `src/__init__.py` to export `build_preprocessor`, `engineer_features`, and `HousingFeatureEngineer`. Then run the full test suite and commit:

```powershell
.venv\Scripts\python -m pytest -v
git -c "safe.directory=$((Get-Location).Path)" add src tests
git -c "safe.directory=$((Get-Location).Path)" commit -m "feat: add leakage-safe preprocessing pipeline"
```

---

### Task 3: Split boundaries and candidate model construction

**Files:**
- Create: `src/train.py`
- Create: `tests/test_train.py`
- Modify: `src/__init__.py`

**Interfaces:**
- Consumes: `validate_training_frame(frame)` and `build_preprocessor(X_train)` from `src.preprocessing`.
- Produces: `split_training_frame(frame, test_size=0.2, random_state=42)`, `build_candidate_models(X_train, random_state=42)`, and `candidate_parameter_grids()`.

- [ ] **Step 1: Write failing split and model-construction tests**

Create `tests/test_train.py`:

```python
from __future__ import annotations

import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from src.train import build_candidate_models, candidate_parameter_grids, split_training_frame


def test_split_training_frame_is_reproducible_and_excludes_identity(housing_frame: pd.DataFrame) -> None:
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


def test_build_candidate_models_has_consistent_model_set(housing_frame: pd.DataFrame) -> None:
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
```

- [ ] **Step 2: Run the tests and confirm the import failure**

Run: `.venv\Scripts\python -m pytest tests/test_train.py -v`

Expected: collection fails because `src.train` does not exist.

- [ ] **Step 3: Implement the raw split before fitted transformations**

Create `src/train.py` with:

```python
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import ID_COLUMN, TARGET_COLUMN, build_preprocessor, validate_training_frame


def split_training_frame(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    validate_training_frame(frame)
    X = frame.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = frame[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
```

- [ ] **Step 4: Implement consistent transformed-target candidate pipelines**

Append to `src/train.py`:

```python
def _wrap_model(preprocessor: Pipeline, model: RegressorMixin) -> TransformedTargetRegressor:
    regressor = Pipeline(
        [("preprocessor", clone(preprocessor)), ("model", model)]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def build_candidate_models(
    X_train: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, TransformedTargetRegressor]:
    preprocessor = build_preprocessor(X_train)
    return {
        "linear_regression": _wrap_model(preprocessor, LinearRegression()),
        "lasso": _wrap_model(preprocessor, Lasso(alpha=0.001, max_iter=20_000)),
        "random_forest": _wrap_model(
            preprocessor,
            RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1),
        ),
        "gradient_boosting": _wrap_model(
            preprocessor,
            GradientBoostingRegressor(random_state=random_state),
        ),
    }


def candidate_parameter_grids() -> Mapping[str, dict[str, list[object]]]:
    return {
        "linear_regression": {},
        "lasso": {"regressor__model__alpha": [0.0001, 0.001, 0.01]},
        "random_forest": {
            "regressor__model__max_depth": [None, 20],
            "regressor__model__min_samples_leaf": [1, 2],
        },
        "gradient_boosting": {
            "regressor__model__n_estimators": [300, 500],
            "regressor__model__learning_rate": [0.03, 0.05],
            "regressor__model__max_depth": [2, 3],
        },
    }
```

- [ ] **Step 5: Run tests and commit**

Run:

```powershell
.venv\Scripts\python -m pytest -v
git -c "safe.directory=$((Get-Location).Path)" add src tests/test_train.py
git -c "safe.directory=$((Get-Location).Path)" commit -m "feat: define model candidates and holdout split"
```

Expected: all tests pass.

---

### Task 4: Cross-validation, holdout evaluation, and interpretation

**Files:**
- Create: `src/evaluate.py`
- Create: `tests/test_evaluate.py`
- Modify: `src/train.py`
- Modify: `src/__init__.py`
- Modify: `tests/test_train.py`

**Interfaces:**
- Consumes: Candidate estimators and parameter grids from `src.train`.
- Produces: `rmsle`, `tune_models`, `select_best_search`, `evaluate_holdout`, `build_error_analysis`, and `feature_importance_table`.

- [ ] **Step 1: Write failing metric and holdout-report tests**

Create `tests/test_evaluate.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.evaluate import build_error_analysis, evaluate_holdout, rmsle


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
```

- [ ] **Step 2: Run evaluation tests and confirm the import failure**

Run: `.venv\Scripts\python -m pytest tests/test_evaluate.py -v`

Expected: collection fails because `src.evaluate` does not exist.

- [ ] **Step 3: Implement metrics and row-level error evidence**

Create `src/evaluate.py`:

```python
from __future__ import annotations

from collections.abc import Mapping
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
```

- [ ] **Step 4: Write failing tuning and selection tests**

Append to `tests/test_train.py`:

```python
from sklearn.dummy import DummyRegressor

from src.train import select_best_search, tune_models


def test_select_best_search_uses_highest_negative_rmsle_score() -> None:
    class Search:
        def __init__(self, score: float) -> None:
            self.best_score_ = score

    name, search = select_best_search({"worse": Search(-0.20), "better": Search(-0.10)})

    assert name == "better"
    assert search.best_score_ == -0.10


def test_tune_models_returns_sorted_comparison(housing_frame: pd.DataFrame) -> None:
    X_train, _, y_train, _ = split_training_frame(housing_frame)
    X_train = X_train[["OverallQual", "GrLivArea"]]
    models = {"dummy": DummyRegressor(strategy="mean")}
    searches, comparison = tune_models(models, {"dummy": {}}, X_train, y_train, n_splits=2)

    assert set(searches) == {"dummy"}
    assert comparison["model"].tolist() == ["dummy"]
    assert comparison.loc[0, "cv_rmsle_mean"] >= 0
```

- [ ] **Step 5: Implement cross-validated tuning and selection**

Add to `src/train.py`:

```python
from typing import Any

from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold

from src.evaluate import rmsle


def tune_models(
    models: Mapping[str, RegressorMixin],
    parameter_grids: Mapping[str, dict[str, list[object]]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, GridSearchCV], pd.DataFrame]:
    scorer = make_scorer(rmsle, greater_is_better=False)
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    searches: dict[str, GridSearchCV] = {}
    rows: list[dict[str, Any]] = []

    for name, model in models.items():
        search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grids[name],
            scoring=scorer,
            cv=folds,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        searches[name] = search
        best_index = search.best_index_
        rows.append(
            {
                "model": name,
                "cv_rmsle_mean": -float(search.best_score_),
                "cv_rmsle_std": float(search.cv_results_["std_test_score"][best_index]),
                "best_parameters": search.best_params_,
            }
        )

    comparison = pd.DataFrame(rows).sort_values("cv_rmsle_mean").reset_index(drop=True)
    return searches, comparison


def select_best_search(searches: Mapping[str, Any]) -> tuple[str, Any]:
    return max(searches.items(), key=lambda item: item[1].best_score_)
```

- [ ] **Step 6: Implement model-importance extraction**

Append to `src/evaluate.py`:

```python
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
```

- [ ] **Step 7: Run all tests and commit**

Run:

```powershell
.venv\Scripts\python -m pytest -v
git -c "safe.directory=$((Get-Location).Path)" add src tests
git -c "safe.directory=$((Get-Location).Path)" commit -m "feat: add cross-validation and error analysis"
```

Expected: all tests pass.

---

### Task 5: Rewritten analytical notebook and report artifacts

**Files:**
- Create: `notebooks/housing_price_analysis.ipynb`
- Create: `reports/model_comparison.csv`
- Create: `reports/holdout_metrics.json`
- Create: `reports/error_analysis.csv`
- Create: `reports/figures/saleprice_distribution.png`
- Create: `reports/figures/quality_vs_price.png`
- Create: `reports/figures/model_comparison.png`
- Create: `reports/figures/holdout_residuals.png`
- Create: `reports/figures/feature_importance.png`

**Interfaces:**
- Consumes: `split_training_frame`, `build_candidate_models`, `candidate_parameter_grids`, `tune_models`, `select_best_search`, `evaluate_holdout`, `build_error_analysis`, and `feature_importance_table`.
- Produces: An executed notebook plus CSV, JSON, and PNG evidence consumed by the README.

- [ ] **Step 1: Place local source data without staging it**

Copy the original capstone data files into the new repo's ignored `data/` directory:

```powershell
Copy-Item -LiteralPath '..\Project\data\train.csv' -Destination 'data\train.csv'
Copy-Item -LiteralPath '..\Project\data\test.csv' -Destination 'data\test.csv'
Copy-Item -LiteralPath '..\Project\data\data_description.txt' -Destination 'data\data_description.txt'
git -c "safe.directory=$((Get-Location).Path)" status --short
```

Expected: none of the copied data files appear in Git status. The notebook requires only `train.csv` for phase-one evaluation.

- [ ] **Step 2: Create the notebook with the approved narrative**

Create `notebooks/housing_price_analysis.ipynb` with these Markdown headings in order:

```markdown
# Ames Housing Price Prediction
## Executive Summary
## 1. Business Question and Stakeholders
## 2. Data Source and Quality Audit
## 3. Focused Exploratory Analysis
## 4. Feature Engineering
## 5. Leakage-Safe Validation Design
## 6. Model Comparison and Tuning
## 7. Final Holdout Evaluation
## 8. Error Analysis
## 9. Feature Interpretation
## 10. Limitations and Responsible Use
## 11. Reproducibility
## 12. Project Provenance
```

The first setup cell must locate the repository root without depending on the launch directory:

```python
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = next(
    path for path in [Path.cwd(), *Path.cwd().parents]
    if (path / "src").exists() and (path / "data").exists()
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import build_error_analysis, evaluate_holdout, feature_importance_table
from src.train import (
    build_candidate_models,
    candidate_parameter_grids,
    select_best_search,
    split_training_frame,
    tune_models,
)

RANDOM_STATE = 42
DATA_PATH = REPO_ROOT / "data" / "train.csv"
FIGURE_DIR = REPO_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
```

- [ ] **Step 3: Add data audit and focused EDA cells**

Load and validate the data, and display exact dimensions and target summary:

```python
housing = pd.read_csv(DATA_PATH)
print(f"Rows: {housing.shape[0]:,}")
print(f"Columns: {housing.shape[1]:,}")
display(housing["SalePrice"].describe().to_frame().T)
```

Create only the approved high-signal exploratory figures. Save each with `dpi=160` and `bbox_inches="tight"`. The distribution figure must compare `SalePrice` with `np.log1p(SalePrice)`. The relationship figure must compare `OverallQual` with `SalePrice` and include a one-sentence Markdown takeaway that describes association rather than causation.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(housing["SalePrice"], kde=True, ax=axes[0], color="#376996")
axes[0].set(title="Sale Price Distribution", xlabel="Sale price (USD)")
sns.histplot(np.log1p(housing["SalePrice"]), kde=True, ax=axes[1], color="#D1495B")
axes[1].set(title="Log-Transformed Sale Price", xlabel="log(1 + sale price)")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "saleprice_distribution.png", dpi=160, bbox_inches="tight")
plt.show()

plt.figure(figsize=(9, 5))
sns.boxplot(data=housing, x="OverallQual", y="SalePrice", color="#7FB069")
plt.title("Sale Price by Overall Quality Rating")
plt.xlabel("Overall quality rating")
plt.ylabel("Sale price (USD)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "quality_vs_price.png", dpi=160, bbox_inches="tight")
plt.show()
```

- [ ] **Step 4: Add leakage-safe split, tuning, and model-comparison cells**

Use only public `src` interfaces:

```python
X_train, X_holdout, y_train, y_holdout = split_training_frame(
    housing,
    test_size=0.2,
    random_state=RANDOM_STATE,
)
models = build_candidate_models(X_train, random_state=RANDOM_STATE)
searches, comparison = tune_models(
    models,
    candidate_parameter_grids(),
    X_train,
    y_train,
    n_splits=5,
    random_state=RANDOM_STATE,
)
best_name, best_search = select_best_search(searches)
best_model = best_search.best_estimator_
display(comparison)
```

Write `comparison` to `reports/model_comparison.csv` and plot `cv_rmsle_mean` with error bars from `cv_rmsle_std` to `reports/figures/model_comparison.png`.

```python
comparison.to_csv(REPO_ROOT / "reports" / "model_comparison.csv", index=False)
plot_data = comparison.sort_values("cv_rmsle_mean", ascending=True)
plt.figure(figsize=(9, 5))
plt.errorbar(
    plot_data["cv_rmsle_mean"],
    plot_data["model"],
    xerr=plot_data["cv_rmsle_std"],
    fmt="o",
    capsize=4,
    color="#376996",
)
plt.title("Five-Fold Cross-Validated Model Comparison")
plt.xlabel("RMSLE (lower is better)")
plt.ylabel("")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "model_comparison.png", dpi=160, bbox_inches="tight")
plt.show()
```

- [ ] **Step 5: Add the one-time holdout and error-analysis cells**

Evaluate the selected model once:

```python
holdout_metrics = evaluate_holdout(best_model, X_holdout, y_holdout)
error_analysis = build_error_analysis(
    best_model,
    X_holdout,
    y_holdout,
    context=X_holdout[["Neighborhood"]],
)

with (REPO_ROOT / "reports" / "holdout_metrics.json").open("w", encoding="utf-8") as handle:
    json.dump({"best_model": best_name, **holdout_metrics}, handle, indent=2)
comparison.to_csv(REPO_ROOT / "reports" / "model_comparison.csv", index=False)
error_analysis.to_csv(REPO_ROOT / "reports" / "error_analysis.csv", index=True)

display(pd.Series(holdout_metrics, name=best_name).to_frame())
display(
    error_analysis.groupby("price_band", observed=True)["absolute_error"]
    .agg(["count", "mean", "median"])
)
```

Create a predicted-versus-residual plot and save it to `reports/figures/holdout_residuals.png`. Display the five largest overpredictions and underpredictions with `actual`, `predicted`, `residual`, `absolute_error`, and `Neighborhood`.

```python
plt.figure(figsize=(9, 5))
sns.scatterplot(data=error_analysis, x="predicted", y="residual", alpha=0.7, color="#376996")
plt.axhline(0, color="#D1495B", linestyle="--", linewidth=1.5)
plt.title("Holdout Residuals by Predicted Sale Price")
plt.xlabel("Predicted sale price (USD)")
plt.ylabel("Residual: actual - predicted (USD)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "holdout_residuals.png", dpi=160, bbox_inches="tight")
plt.show()

display(error_analysis.nsmallest(5, "residual"))
display(error_analysis.nlargest(5, "residual"))
```

- [ ] **Step 6: Add feature interpretation and limitations**

Generate the model-dependent importance table:

```python
importance = feature_importance_table(best_model, top_n=15)
display(importance)
```

Save a horizontal importance chart to `reports/figures/feature_importance.png`. Explain that importance is predictive rather than causal, that the data represents Ames, Iowa sales from 2006–2010, and that temporal and geographic drift limit present-day pricing use.

```python
plot_importance = importance.sort_values("absolute_importance", ascending=True)
plt.figure(figsize=(10, 7))
plt.barh(plot_importance["feature"], plot_importance["absolute_importance"], color="#7FB069")
plt.title(f"Top Predictive Features: {best_name.replace('_', ' ').title()}")
plt.xlabel("Absolute model importance")
plt.ylabel("")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "feature_importance.png", dpi=160, bbox_inches="tight")
plt.show()
```

- [ ] **Step 7: Execute the notebook from a clean kernel**

Run:

```powershell
.venv\Scripts\jupyter nbconvert --to notebook --execute notebooks/housing_price_analysis.ipynb --output housing_price_analysis.ipynb --output-dir notebooks --ExecutePreprocessor.timeout=1800
```

Expected: exit code 0; all report CSV, JSON, and PNG files exist; no traceback output appears in the notebook.

- [ ] **Step 8: Verify report traceability and commit**

Run:

```powershell
.venv\Scripts\python -c "import json, pathlib, pandas as pd; root=pathlib.Path('.'); print(pd.read_csv(root/'reports/model_comparison.csv')); print(json.loads((root/'reports/holdout_metrics.json').read_text()))"
.venv\Scripts\python -m pytest -v
git -c "safe.directory=$((Get-Location).Path)" status --short
```

Inspect Git status to confirm no raw CSV or serialized model is staged. Then commit:

```powershell
git -c "safe.directory=$((Get-Location).Path)" add notebooks reports src tests
git -c "safe.directory=$((Get-Location).Path)" commit -m "feat: add reproducible housing analysis notebook"
```

---

### Task 6: Recruiter-first README and final portfolio verification

**Files:**
- Create: `README.md`
- Modify: `data/README.md`
- Modify: `notebooks/housing_price_analysis.ipynb` only if traceability review finds a mismatched statement.

**Interfaces:**
- Consumes: The exact values in `reports/model_comparison.csv` and `reports/holdout_metrics.json`, plus committed figures.
- Produces: The public hiring-team entry point and a verified phase-one repository.

- [ ] **Step 1: Read the executed evidence before writing claims**

Run:

```powershell
.venv\Scripts\python -c "import json, pathlib, pandas as pd; root=pathlib.Path('.'); print(pd.read_csv(root/'reports/model_comparison.csv').to_string(index=False)); print(json.dumps(json.loads((root/'reports/holdout_metrics.json').read_text()), indent=2))"
```

Use only the printed model name and metric values in README result claims. Round RMSLE and R² to three decimals and dollar MAE/RMSE to the nearest whole dollar; retain full precision in the JSON artifact.

- [ ] **Step 2: Write the 30-second README opening**

Create `README.md` with this opening structure:

```markdown
# Ames Housing Price Prediction

An interpretable, leakage-safe regression study of the factors associated with residential sale prices in Ames, Iowa.

## At a Glance

- **Business question:** Which property characteristics are most useful for explaining and predicting sale price?
- **Data:** 1,460 labeled residential sales with 79 explanatory variables.
- **Approach:** Reproducible feature engineering, five-fold cross-validation, four regression families, and a one-time holdout evaluation.
- **Result:** The selected model and its observed RMSLE, dollar MAE, dollar RMSE, and R² are reported from `reports/holdout_metrics.json`.

![Cross-validated model comparison](reports/figures/model_comparison.png)

[View the analysis notebook](notebooks/housing_price_analysis.ipynb) · [Review the methodology](#methodology) · [Reproduce the project](#reproduce-the-project)
```

Replace the generic Result sentence with one sentence containing the exact observed model name and rounded values from Step 1. Do not claim “high accuracy” or imply deployment.

- [ ] **Step 3: Write the analyst-facing middle sections**

Add:

```markdown
## Business Context
## Data
## Key Findings
## Error Analysis
## Limitations and Responsible Use
```

Use the distribution, quality-versus-price, and residual figures. Every finding must cite a notebook section or report artifact. Describe patterns as associations. State that the dataset is historical, geographically limited, and unsuitable for current appraisal without retraining and additional validation.

- [ ] **Step 4: Write the technical-review sections**

Add:

```markdown
## Methodology
### Leakage controls
### Feature engineering
### Model comparison and tuning
### Final holdout evaluation
## Repository Structure
## Reproduce the Project
## Project Provenance
## License
```

Before a remote exists, the local reproduction section must include:

```powershell
cd ames-housing-price-prediction
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\jupyter lab
```

When the user separately approves publication and supplies or creates the GitHub repository, prepend the exact observed clone command in the same commit that adds the remote. Also include POSIX activation and launch commands for macOS/Linux readers.

In Project Provenance, state that the project began as a WGU D502 capstone and was subsequently rewritten for portfolio presentation with a leakage-safe pipeline, reproducible validation, error analysis, tests, and revised documentation. Do not include or link assessment prompts or original submission materials.

- [ ] **Step 5: Run automated verification**

Run:

```powershell
.venv\Scripts\python -m pytest -v
.venv\Scripts\jupyter nbconvert --to notebook --execute notebooks/housing_price_analysis.ipynb --output verification.ipynb --output-dir "$env:TEMP" --ExecutePreprocessor.timeout=1800
git -c "safe.directory=$((Get-Location).Path)" diff --check
git -c "safe.directory=$((Get-Location).Path)" status --short
```

Expected: all tests pass, notebook execution exits 0, `git diff --check` reports no whitespace errors, and Git status contains only intended README or documentation changes.

- [ ] **Step 6: Perform the portfolio acceptance review**

Check each condition against concrete files:

```text
README opening identifies problem, data, approach, selected model, and metrics.
README metrics exactly match reports/holdout_metrics.json after documented rounding.
Notebook metrics match the committed report artifacts.
No WGU assessment prompt, form, example answer, or original report is tracked.
No raw CSV, IDE folder, model binary, or notebook checkpoint is tracked.
Preprocessing is fitted only within training folds and then applied to validation/holdout data.
The holdout result appears only after model selection in the notebook.
All five selected figures have a question and a written takeaway.
Project provenance distinguishes academic origin from portfolio enhancement.
```

Verify tracked-file boundaries with:

```powershell
git -c "safe.directory=$((Get-Location).Path)" ls-files
git -c "safe.directory=$((Get-Location).Path)" grep -n -I -E "Task 1|Task 2|Task 3|assessment prompt|example answer" -- . ":(exclude)docs/specs/*" ":(exclude)docs/plans/*"
```

Review every match manually; descriptive provenance is allowed, copied assessment material is not.

- [ ] **Step 7: Commit the phase-one portfolio**

```powershell
git -c "safe.directory=$((Get-Location).Path)" add README.md data/README.md notebooks reports src tests requirements.txt .gitignore LICENSE
git -c "safe.directory=$((Get-Location).Path)" commit -m "docs: present D502 project for hiring teams"
git -c "safe.directory=$((Get-Location).Path)" status --short
git -c "safe.directory=$((Get-Location).Path)" log --oneline --decorate -6
```

Expected: clean working tree and an intentional sequence of foundation, preprocessing, modeling, notebook, and portfolio-documentation commits.

---

## Execution Notes

- Use the repository's command-scoped `safe.directory` exception when Git reports ownership mismatch; do not change the user's global Git configuration.
- The empty local `docs/superpowers/` directory is not tracked and must not be added. Do not alter Windows ACLs solely to remove it.
- Keep `docs/specs/` and `docs/plans/` neutral; no public repository path should contain a workflow-tool name.
- The notebook rewrite must preserve valuable analytical ideas from the original work while using newly implemented code and independently generated explanations.
- Do not create or connect a GitHub remote during implementation. Publication is a separate user-approved action.

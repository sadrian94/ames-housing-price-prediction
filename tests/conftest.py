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

# Ames Housing Price Prediction

An interpretable, leakage-safe regression study of the factors associated with residential sale prices in Ames, Iowa.

## At a Glance

- **Business question:** Which property characteristics are most useful for explaining and predicting sale price?
- **Data:** 1,460 labeled residential sales with 79 explanatory variables.
- **Approach:** Reproducible feature engineering, five-fold cross-validation, four regression families, and a one-time holdout evaluation.
- **Result:** `gradient_boosting` was the observed winner, with 0.133 RMSLE, $15,887 MAE, $26,976 RMSE, and 0.905 R² on the 292-sale holdout ([metrics](reports/holdout_metrics.json)).

![Cross-validated model comparison](reports/figures/model_comparison.png)

**Question:** Which candidate generalized best during five-fold cross-validation? **Takeaway:** Gradient boosting had the lowest finite mean CV RMSLE (0.126); the unregularized linear baseline produced a non-finite score and is disclosed in the [comparison artifact](reports/model_comparison.csv). **So what:** Model selection used development-set evidence, not the final holdout result.

[View the analysis notebook](notebooks/housing_price_analysis.ipynb) · [Review the methodology](#methodology) · [Reproduce the project](#reproduce-the-project)

## Business Context

Sale-price estimates can help an analytics or valuation team understand which recorded property characteristics carry predictive signal and where a model is likely to miss by a material amount. This project answers that narrower benchmarking question. It does not estimate causal renovation returns, produce current appraisals, or replace local professional judgment.

## Data

The analysis uses the 1,460 labeled rows in the Kaggle *House Prices: Advanced Regression Techniques* training file, derived from the Ames Housing dataset. Each row represents one residential sale in Ames, Iowa, from 2006 through 2010. The target is `SalePrice`; `Id` is retained for traceability but excluded from modeling. See the notebook's [data audit](notebooks/housing_price_analysis.ipynb) and the [local data instructions](data/README.md).

![Sale price and log-sale-price distributions](reports/figures/saleprice_distribution.png)

**Question:** Is the development target naturally suited to ordinary dollar-scale fitting? **Takeaway:** The 1,168 development sale prices have a pronounced right tail, while `log(1 + SalePrice)` is more symmetric. The 292 holdout target values were not inspected for this view. **So what:** The models fit the log-transformed target and use RMSLE so proportional error remains central.

![Sale price by overall quality](reports/figures/quality_vs_price.png)

**Question:** Does one high-signal property measure show a clear descriptive relationship with price? **Takeaway:** In the development partition, higher overall-quality ratings are associated with higher median prices and wider price ranges. **So what:** The pattern supports including quality as a predictor, but it does not show that changing a rating would cause a price change; holdout target relationships were not used.

Raw competition files are intentionally excluded from version control. The repository tracks only code, documentation, tests, and reproducible analytical outputs.

## Key Findings

1. **Gradient boosting led the model comparison.** Its five-fold CV RMSLE was 0.126, compared with 0.138 for lasso and 0.146 for random forest. Linear regression remained visible as a non-finite baseline rather than being silently removed ([model comparison](reports/model_comparison.csv), notebook section 6).
2. **Aggregate holdout metrics concealed uneven errors.** On the reserved 292 sales, gradient boosting recorded 0.133 RMSLE, $15,887 MAE, $26,976 RMSE, and 0.905 R² ([holdout metrics](reports/holdout_metrics.json), notebook section 7).
3. **Model reliance concentrated in a few property signals.** Overall quality (0.389) and above-ground living area (0.170) were the two largest fitted-model importances in the executed notebook. These values describe predictive reliance, not causal effects or market-wide dollar values.

![Top predictive feature importances](reports/figures/feature_importance.png)

**Question:** Which transformed inputs did the selected model rely on most? **Takeaway:** Overall quality and above-ground living area had the two largest absolute importances. **So what:** Reviewers can see what drives predictions, while treating these importances as model-specific signals rather than renovation advice.

## Error Analysis

Residuals are defined as actual minus predicted price: positive values are underpredictions, and negative values are overpredictions.

![Holdout residuals by predicted price](reports/figures/holdout_residuals.png)

**Question:** Where do practically large misses occur? **Takeaway:** Errors spread more widely at higher predicted prices. The highest actual-price quartile had $31,196 mean absolute error, and the largest miss was a $184,880 underprediction on a $755,000 NoRidge sale ([row-level error analysis](reports/error_analysis.csv), notebook section 8). **So what:** Aggregate scores conceal meaningful tail risk, especially for high-price homes.

![Mean holdout residual by neighborhood](reports/figures/neighborhood_error.png)

**Question:** Do observed errors shift systematically across neighborhoods? **Takeaway:** Among the 12 neighborhoods with at least 10 holdout sales, NridgHt had the highest observed MAE ($43,821; n=16) and a +$21,278 mean residual, while Timber averaged −$20,277 (n=10). Positive residuals indicate underprediction and negative residuals indicate overprediction ([group summary](reports/neighborhood_error_summary.csv)). **So what:** The differences identify monitoring candidates, not stable neighborhood effects: they come from one split, have no confidence intervals, and remain sample-sensitive even after the 10-sale screen.

## Limitations and Responsible Use

- The data is historical and geographically limited to Ames, Iowa, sales from 2006–2010. Market drift, inflation, construction practices, and regional differences constrain generalization.
- A random holdout estimates performance for records resembling this historical sample; it is not temporal validation on newer sales or external validation in another market.
- Feature importance and exploratory patterns are associations, not causal estimates.
- One holdout split leaves uncertainty around reported metrics, and rare high-price properties can dominate large dollar errors.
- The neighborhood screen is exploratory. A 10-sale threshold limits the smallest groups but does not provide repeated-split stability, confidence intervals, causal evidence, or a fairness assessment.
- The dataset does not establish fairness across protected or policy-relevant groups.
- The model is unsuitable for current appraisal, lending, taxation, insurance, or other consequential use without retraining on current data, external and temporal validation, bias testing, governance, monitoring, and human review.

## Methodology

### Leakage controls

An 80/20 split (`random_state=42`) reserved the 292-row holdout before tuning. Only the 1,168-row development partition entered shuffled five-fold cross-validation. Feature engineering, imputation, encoding, scaling, and target transformation live inside each scikit-learn estimator, so learned preprocessing is fitted on the relevant training fold and then applied to validation rows. The holdout is evaluated only after the CV winner is selected.

### Feature engineering

The pipeline derives total finished basement area, total bathrooms, age at sale, remodeling status, and total porch area. Numeric fields use median imputation and standardization. Categorical missingness is never replaced by the most frequent category: dictionary-defined structural absence (including alleys, basement, fireplace, garage, pool, fence, masonry-veneer, and miscellaneous-feature fields) becomes `NotPresent`, while other categorical missingness becomes `MissingUnknown`. Nominal sentinels receive dedicated one-hot features, and ordered fields use explicit category sequences. The target is fitted as `log1p(SalePrice)` and converted back to dollars for evaluation.

### Model comparison and tuning

The same CV design and RMSLE scorer compare linear regression, lasso, random forest, and gradient boosting. Grid search covers the committed parameter grids without using holdout performance. Grid search and random forest default to deterministic single-process execution (`n_jobs=1`) to avoid nested Windows worker cleanup warnings; callers can explicitly opt into more workers. The complete scores and selected parameters are in [`reports/model_comparison.csv`](reports/model_comparison.csv).

### Final holdout evaluation

The selected gradient-boosting pipeline is evaluated once on the untouched holdout. Before that point, full-data work is limited to schema, row-count, identifier, missingness, and target-validity checks; all target summaries and predictor-to-target EDA use only the development partition. RMSLE measures proportional error; MAE shows average absolute dollar error; RMSE gives more weight to large dollar misses; and R² summarizes explained variance for this fixed split. Full-precision values remain in [`reports/holdout_metrics.json`](reports/holdout_metrics.json).

## Repository Structure

| Path | Purpose |
| --- | --- |
| `notebooks/housing_price_analysis.ipynb` | Executed narrative analysis and evidence trail |
| `src/` | Preprocessing, model selection, and evaluation interfaces |
| `tests/` | Automated checks for schema, preprocessing, training, and metrics |
| `reports/` | Versioned metrics, row-level error analysis, and figures |
| `data/README.md` | Source instructions and raw-data boundary |
| `docs/` | Portfolio design and implementation documentation |

## Reproduce the Project

Python 3.11 is supported. First, download `train.csv` by following [`data/README.md`](data/README.md); the raw file stays local and untracked.

From the parent directory containing the local project checkout on Windows PowerShell:

```powershell
cd ames-housing-price-prediction
py -3.11 --version
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\jupyter lab
```

If the `py` launcher is unavailable, verify the fallback interpreter **before** creating the environment:

```powershell
python --version
# Continue only if the output confirms Python 3.11.x:
python -m venv .venv

# Or use the full path to a known Python 3.11 interpreter:
& 'C:\Path\To\Python311\python.exe' -m venv .venv
```

On macOS or Linux:

```bash
cd ames-housing-price-prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Open `notebooks/housing_price_analysis.ipynb` and run all cells. For a non-interactive verification run, use:

```powershell
.venv\Scripts\jupyter nbconvert --to notebook --execute notebooks/housing_price_analysis.ipynb --output verification.ipynb --output-dir "$env:TEMP" --ExecutePreprocessor.timeout=1800
.venv\Scripts\python -m pytest -v
```

## Project Provenance

This project began as a WGU D502 capstone and was subsequently rewritten for portfolio presentation with a leakage-safe pipeline, reproducible validation, error analysis, tests, and revised documentation. Assessment prompts and original submission materials are neither included nor linked.

## License

The [MIT License](LICENSE) covers this repository's code and original project documentation only. It does **not** cover the source Ames/Kaggle data. This repository does not assert redistribution rights for the dataset or competition files. Obtain the data directly from the [Kaggle data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and use it under the applicable [competition rules](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules) and source terms; see [`data/README.md`](data/README.md) for the full boundary.

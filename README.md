# Ames Housing Price Prediction

An interpretable, leakage-safe regression study of the factors associated with residential sale prices in Ames, Iowa.

## At a Glance

- **Business question:** Which property characteristics are most useful for explaining and predicting sale price?
- **Data:** 1,460 labeled residential sales with 79 explanatory variables.
- **Approach:** Reproducible feature engineering, five-fold cross-validation, four regression families, and a one-time holdout evaluation.
- **Result:** `gradient_boosting` was the observed winner, with 0.132 RMSLE, $15,674 MAE, $25,920 RMSE, and 0.912 R² on the 292-sale holdout ([metrics](reports/holdout_metrics.json)).

![Cross-validated model comparison](reports/figures/model_comparison.png)

**Question:** Which candidate generalized best during five-fold cross-validation? **Takeaway:** Gradient boosting had the lowest finite mean CV RMSLE (0.125); the unregularized linear baseline produced a non-finite score and is disclosed in the [comparison artifact](reports/model_comparison.csv). **So what:** Model selection used development-set evidence, not the final holdout result.

[View the analysis notebook](notebooks/housing_price_analysis.ipynb) · [Review the methodology](#methodology) · [Reproduce the project](#reproduce-the-project)

## Business Context

Sale-price estimates can help an analytics or valuation team understand which recorded property characteristics carry predictive signal and where a model is likely to miss by a material amount. This project answers that narrower benchmarking question. It does not estimate causal renovation returns, produce current appraisals, or replace local professional judgment.

## Data

The analysis uses the 1,460 labeled rows in the Kaggle *House Prices: Advanced Regression Techniques* training file, derived from the Ames Housing dataset. Each row represents one residential sale in Ames, Iowa, from 2006 through 2010. The target is `SalePrice`; `Id` is retained for traceability but excluded from modeling. See the notebook's [data audit](notebooks/housing_price_analysis.ipynb) and the [local data instructions](data/README.md).

![Sale price and log-sale-price distributions](reports/figures/saleprice_distribution.png)

**Question:** Is the target naturally suited to ordinary dollar-scale fitting? **Takeaway:** Observed sale prices have a pronounced right tail, while `log(1 + SalePrice)` is more symmetric. **So what:** The models fit the log-transformed target and use RMSLE so proportional error remains central.

![Sale price by overall quality](reports/figures/quality_vs_price.png)

**Question:** Does one high-signal property measure show a clear descriptive relationship with price? **Takeaway:** Higher overall-quality ratings are associated with higher median prices and wider price ranges in these sales. **So what:** The pattern supports including quality as a predictor, but it does not show that changing a rating would cause a price change.

Raw competition files are intentionally excluded from version control. The repository tracks only code, documentation, tests, and reproducible analytical outputs.

## Key Findings

1. **Gradient boosting led the model comparison.** Its five-fold CV RMSLE was 0.125, compared with 0.139 for lasso and 0.146 for random forest. Linear regression remained visible as a non-finite baseline rather than being silently removed ([model comparison](reports/model_comparison.csv), notebook section 6).
2. **Aggregate holdout metrics concealed uneven errors.** On the reserved 292 sales, gradient boosting recorded 0.132 RMSLE, $15,674 MAE, $25,920 RMSE, and 0.912 R² ([holdout metrics](reports/holdout_metrics.json), notebook section 7).
3. **Model reliance concentrated in a few property signals.** Overall quality (0.388) and above-ground living area (0.170) were the two largest fitted-model importances in the executed notebook. These values describe predictive reliance, not causal effects or market-wide dollar values.

![Top predictive feature importances](reports/figures/feature_importance.png)

**Question:** Which transformed inputs did the selected model rely on most? **Takeaway:** Overall quality and above-ground living area had the two largest absolute importances. **So what:** Reviewers can see what drives predictions, while treating these importances as model-specific signals rather than renovation advice.

## Error Analysis

Residuals are defined as actual minus predicted price: positive values are underpredictions, and negative values are overpredictions.

![Holdout residuals by predicted price](reports/figures/holdout_residuals.png)

**Question:** Where do practically large misses occur? **Takeaway:** Errors spread more widely at higher predicted prices. The highest actual-price quartile had $30,265 mean absolute error, and the largest miss was a $180,515 underprediction on a $755,000 NoRidge sale ([row-level error analysis](reports/error_analysis.csv), notebook section 8). **So what:** Aggregate scores conceal meaningful tail risk, especially for high-price homes.

## Limitations and Responsible Use

- The data is historical and geographically limited to Ames, Iowa, sales from 2006–2010. Market drift, inflation, construction practices, and regional differences constrain generalization.
- A random holdout estimates performance for records resembling this historical sample; it is not temporal validation on newer sales or external validation in another market.
- Feature importance and exploratory patterns are associations, not causal estimates.
- One holdout split leaves uncertainty around reported metrics, and rare high-price properties can dominate large dollar errors.
- The dataset does not establish fairness across protected or policy-relevant groups.
- The model is unsuitable for current appraisal, lending, taxation, insurance, or other consequential use without retraining on current data, external and temporal validation, bias testing, governance, monitoring, and human review.

## Methodology

### Leakage controls

An 80/20 split (`random_state=42`) reserved the 292-row holdout before tuning. Only the 1,168-row development partition entered shuffled five-fold cross-validation. Feature engineering, imputation, encoding, scaling, and target transformation live inside each scikit-learn estimator, so learned preprocessing is fitted on the relevant training fold and then applied to validation rows. The holdout is evaluated only after the CV winner is selected.

### Feature engineering

The pipeline derives total finished basement area, total bathrooms, age at sale, remodeling status, and total porch area. Numeric fields use median imputation and standardization; ordered quality fields use explicit ordinal encodings; other categorical fields use most-frequent imputation and one-hot encoding. The target is fitted as `log1p(SalePrice)` and converted back to dollars for evaluation.

### Model comparison and tuning

The same CV design and RMSLE scorer compare linear regression, lasso, random forest, and gradient boosting. Grid search covers the committed parameter grids without using holdout performance. The complete scores and selected parameters are in [`reports/model_comparison.csv`](reports/model_comparison.csv).

### Final holdout evaluation

The selected gradient-boosting pipeline is evaluated once on the untouched holdout. RMSLE measures proportional error; MAE shows average absolute dollar error; RMSE gives more weight to large dollar misses; and R² summarizes explained variance for this fixed split. Full-precision values remain in [`reports/holdout_metrics.json`](reports/holdout_metrics.json).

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
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\jupyter lab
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

Code and original project documentation are available under the [MIT License](LICENSE). The source dataset remains subject to its distributor's terms and is not redistributed here.

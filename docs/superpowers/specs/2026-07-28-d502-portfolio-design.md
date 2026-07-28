# D502 Portfolio Enrichment Design

**Date:** 2026-07-28  
**Project:** Ames Housing Price Prediction  
**Audience:** Data Analyst and Data Scientist / Machine Learning hiring teams  
**Status:** Approved

## 1. Objective

Transform the existing WGU D502 capstone work into a polished, public, employer-facing GitHub portfolio project. The repository must communicate business value quickly to recruiters while providing enough technical depth for data science and machine learning reviewers to assess the methodology, reproducibility, and quality of the implementation.

Phase one will deliver a high-quality GitHub repository and a rewritten notebook. An interactive demo may be added later as a separate phase.

## 2. Positioning

The project will be presented as:

> **Ames Housing Price Prediction: Interpretable Regression and Leakage-Safe Model Evaluation**

The repository will use a dual-layer communication strategy:

- The README's opening sections will emphasize the business question, key findings, model results, and practical limitations for recruiters and data analyst reviewers.
- Later README sections, the notebook, source modules, and tests will document preprocessing, validation, model comparison, error analysis, and reproducibility for data science and machine learning reviewers.

All public-facing prose, chart labels, documentation, and notebook narrative will be written in English for the United States job market.

## 3. Scope and Provenance

The public portfolio repository will be created as a new project inside the D502 course directory. The original academic submission will remain unchanged outside the public repository.

The public repository will not contain WGU assessment prompts, forms, example submissions, evaluation materials, or the original submitted report. Its README will state that the work originated as a WGU capstone and was subsequently redesigned and strengthened as a portfolio project. This statement will distinguish the historical academic work from later engineering, validation, documentation, and presentation improvements.

Dataset redistribution will be decided only after the source and license are verified. Until then, the repository will provide source, download, placement, and usage instructions rather than assuming the raw CSV files may be committed.

## 4. Repository Structure

```text
ames-housing-price-prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── notebooks/
│   └── housing_price_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── reports/
│   └── figures/
├── tests/
│   └── test_preprocessing.py
└── docs/
    └── superpowers/
        └── specs/
```

Responsibilities are deliberately narrow:

- `README.md` is the primary hiring-team entry point.
- `notebooks/` contains the end-to-end analytical narrative.
- `src/` contains reusable preprocessing, training, and evaluation logic.
- `tests/` protects the highest-risk preprocessing behavior.
- `data/README.md` documents the dataset source, license, acquisition, and expected local layout.
- `reports/figures/` contains only the figures selected for the README and final analysis.
- `docs/superpowers/specs/` contains the approved design and future implementation plans.

## 5. Notebook Rewrite

A new portfolio notebook will be written rather than incrementally editing the original capstone notebook. The original notebook will remain outside the public repository as a historical record.

The rewritten notebook will follow this order:

1. Executive summary
2. Problem framing, stakeholders, and success measures
3. Data source and data-quality audit
4. Focused exploratory analysis
5. Feature engineering
6. Leakage-safe preprocessing
7. Consistent model comparison and tuning
8. Final holdout evaluation
9. Error analysis
10. Feature interpretation and practical findings
11. Limitations and next steps
12. Project provenance

The notebook will run from top to bottom in a clean environment with deterministic random seeds. It will import the reusable preprocessing and evaluation logic from `src/` instead of maintaining a second implementation inside notebook cells. Outputs will be intentionally limited to decision-relevant tables and figures.

## 6. Data and Modeling Flow

The fixed data flow is:

```text
raw data
→ schema validation
→ train/holdout split
→ preprocessing fitted on training data only
→ cross-validation and tuning within training data
→ final one-time holdout evaluation
→ interpretation and error analysis
```

The implementation will use a fixed random seed and an approximately 80/20 train/holdout split. Model selection and tuning will occur only through five-fold cross-validation within the training partition. The holdout set will be evaluated once after model selection.

Preprocessing will include:

- Median imputation for numeric features.
- Explicit missing-value handling for categorical features.
- One-hot encoding with unknown-category handling.
- Explicit, reviewable category orders for ordinal features.
- Scaling only where the estimator requires or benefits from it.
- Feature engineering inside the fitted pipeline so training and holdout data receive identical transformations.
- A consistent log transformation for `SalePrice`, with predictions converted back to dollars for interpretation.

The initial model set will remain focused:

- Linear Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor

All candidates will use the same partitions and evaluation framework. Additional models will be added only if they answer a specific analytical question rather than merely increasing model count.

## 7. Evaluation and Error Analysis

Model selection will use RMSLE as the primary cross-validation metric because the target is log-transformed and proportional errors matter across the housing-price range. Final reporting will include:

- Cross-validated RMSLE mean and standard deviation for model selection and stability.
- Holdout MAE and RMSE in dollars for non-technical interpretability.
- Holdout R² as a supplementary measure.

The README and notebook will clearly distinguish log-scale metrics from dollar-scale metrics.

Error analysis will examine:

- Performance across price ranges.
- The largest overpredictions and underpredictions.
- Systematic residual patterns by relevant groups such as neighborhood or house type.
- Sensitivity to extreme properties and outliers.

Interpretation will describe associations and predictive importance without presenting correlation as causation.

## 8. README Experience

The README will support three reading depths.

### 30-second scan

- One-sentence value proposition.
- Three or four evidence-backed result highlights.
- A model-comparison figure or table.
- Direct links to the notebook and reproduction instructions.

### Three-minute review

- Business question and stakeholders.
- Data overview.
- Key findings and selected exploratory figures.
- Model result and practical interpretation.
- Limitations and responsible-use boundaries.

### Technical review

- Feature and preprocessing pipeline.
- Leakage controls.
- Validation and metric choices.
- Error analysis.
- Repository structure and reproducibility instructions.
- Project provenance.

Every quantitative claim in the README must be traceable to notebook output. The repository will not describe a Kaggle submission as a deployed business system.

## 9. Visual Evidence

The public narrative will use a small set of high-signal figures:

- Sale-price distribution before and after transformation.
- One or two feature-to-price relationships that support a finding.
- Cross-validation model comparison.
- Holdout residual or grouped error analysis.
- Feature importance or Lasso coefficient interpretation.

Each figure must answer a stated question and include a concise takeaway. Generic exploratory charts without a role in the analysis will be omitted.

## 10. Safeguards and Tests

The implementation will fail with a clear message when required data files or schema fields are missing. Previously unseen categorical values must not break inference. Preprocessing must produce aligned, missing-value-free matrices for training and holdout data.

Tests will focus on high-risk behavior:

- Required-column and input-schema checks.
- Missing-value handling.
- Unseen categorical values.
- Consistent output feature alignment.
- Separation of preprocessing fit from holdout transformation.

The notebook will be verified by executing it from start to finish in the documented environment.

## 11. Phase-One Deliverables

Phase one includes:

- English recruiter-first README.
- Rewritten, reproducible notebook.
- Leakage-safe preprocessing, training, and evaluation modules.
- Selected figures.
- Dataset source, license, and acquisition documentation.
- Reproducible Python environment definition.
- Focused tests.
- Clear provenance and limitations.
- Clean, intentional Git history.

Phase one excludes:

- Interactive web demo.
- API or cloud deployment.
- Large MLOps or CI infrastructure.
- WGU assessment materials or original submission documents.
- Model expansion without a defined analytical purpose.

## 12. Acceptance Criteria

The project is complete when:

1. A fresh clone can reproduce the environment and execute the notebook using the documented steps.
2. The notebook runs from top to bottom without errors and produces deterministic results within normal numerical tolerances.
3. The holdout set remains unused until model selection is complete.
4. Every primary README metric is traceable to notebook output.
5. A recruiter can identify the problem, approach, result, and candidate contribution in approximately 30 seconds.
6. A technical reviewer can verify the preprocessing, validation, model comparison, and error-analysis approach.
7. Academic source work and later portfolio enhancements are clearly distinguished.
8. No WGU assessment prompt, example answer, form, or original submitted report is included in the public repository.

## 13. Deferred Phase

An interactive prediction demo may be designed after phase one is accepted. It will consume the same fitted preprocessing and model interface rather than introduce a separate prediction implementation.

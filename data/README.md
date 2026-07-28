# Data Files

This project uses the Kaggle *House Prices: Advanced Regression Techniques* files derived from the Ames Housing dataset. The analysis covers 1,460 residential sales recorded in Ames, Iowa, from 2006 through 2010.

Obtain the files from the [House Prices: Advanced Regression Techniques data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), review the applicable [competition rules](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules), and place the downloaded files in this `data/` directory. The competition documentation identifies `data_description.txt` as Dean De Cock's field description, lightly edited for the competition column names; the original dataset is described in De Cock's [Ames Housing paper](https://jse.amstat.org/v19n3/decock.pdf).

Expected local files and verified shapes:

| File | Use in this repository | Expected shape or contents |
| --- | --- | --- |
| `train.csv` | Required | 1,460 rows × 81 columns; includes `SalePrice` |
| `test.csv` | Optional; not consumed by the analysis | 1,459 rows × 80 columns; excludes `SalePrice` |
| `data_description.txt` | Optional reference | Field definitions supplied with the competition |

## Data Boundary

Raw competition data is intentionally not redistributed by this repository and is excluded by `.gitignore`. Keep downloaded files in this directory; do not commit them. Versioned files under `reports/` are derived analytical evidence, not replacements for the source records.

The repository's [MIT license](../LICENSE) applies to its code and original documentation only. It does not license the source data or Kaggle competition files. This project does not assert dataset redistribution rights; each user must obtain the data from the source and comply with its terms and rules.

The historical Ames sample is appropriate for reproducing this benchmark. It is not evidence that the fitted model is suitable for current appraisal or use in another market without current data and additional validation.

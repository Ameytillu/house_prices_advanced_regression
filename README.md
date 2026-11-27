# House Prices: Advanced Regression Techniques

Predicting home sale prices in Ames, Iowa for the Kaggle competition
[House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

## Problem

Each house has 79 features (size, quality, age, neighborhood, garage, basement, and more).
The goal is to predict the sale price of 1,459 test houses. Submissions are scored on RMSE
between the log of the predicted and actual price, so the score reflects percentage error.

## Approach

1. **Target:** trained on `log(SalePrice)` to fix skew and match the competition metric
2. **Outliers:** removed two very large houses that were partial sales at low prices
3. **Missing values:** filled "NA" as "None"/0 where it means the house has no pool, garage, basement, etc.; filled lot frontage with the neighborhood median
4. **Feature engineering:** total square footage, total bathrooms, house age, quality x size interactions, yes/no flags, ordinal quality scores
5. **Skew correction:** Box-Cox transform on skewed numeric features (for linear models)
6. **Models:** Lasso, ElasticNet, Ridge, Kernel Ridge, SVR, Gradient Boosting, HistGradientBoosting
7. **Validation:** 10-fold cross-validation with out-of-fold predictions
8. **Blending:** non-negative weights fitted on out-of-fold predictions, checked with nested CV

## Results (10-fold CV RMSE on log price)

| Model | CV RMSE |
|---|---|
| Lasso | 0.1097 |
| ElasticNet | 0.1098 |
| SVR | 0.1114 |
| Ridge | 0.1116 |
| Gradient Boosting | 0.1118 |
| HistGradientBoosting | 0.1170 |
| Kernel Ridge | 0.1180 |
| **Blend (Lasso 0.43, GradBoost 0.36, SVR 0.21)** | **0.1061** |

Kaggle public leaderboard score: _add yours here after submitting_

## How to run

1. Download `train.csv` and `test.csv` from the
   [competition data page](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
   and put them in the `data/` folder.
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run the notebook:
   ```bash
   jupyter notebook house_prices_notebook.ipynb
   ```
   It writes `submission.csv` when it finishes (takes about 2 minutes).

## Project structure

```
house-prices-regression/
├── house_prices_notebook.ipynb   # full analysis, explained step by step
├── data/                         # put Kaggle CSVs here (not tracked by git)
├── requirements.txt
└── README.md
```

## What I learned

_Write 3-5 points in your own words: what surprised you, what worked, what didn't._

## Next steps

- Add LightGBM / XGBoost to the blend
- Tune hyperparameters with Optuna
- Try target encoding for Neighborhood

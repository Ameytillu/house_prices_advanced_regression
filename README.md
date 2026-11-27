# House Prices: Advanced Regression Techniques

Predicting home sale prices in Ames, Iowa for the Kaggle competition
[House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

**🔗 Live app: [Try the House Price Predictor](https://housepricesadvancedregression-97jeyfsjb5wmoqzjynf3a4.streamlit.app/)**

The project covers the full workflow: data cleaning, feature engineering, training and comparing 7 regression models,
blending the best ones, and serving the final model in a Streamlit web app.

**Result:** a blend of Lasso, Gradient Boosting and SVR with a **10-fold CV RMSE of 0.1061** (on log price)
and a **Kaggle public leaderboard score of 0.12159**.

---

## Problem

Each house has 79 features (size, quality, age, neighborhood, garage, basement, and more).
The goal is to predict the sale price of 1,459 test houses.

Submissions are scored on **RMSE between the log of the predicted and the log of the actual price**,
so a 10% miss on a cheap house costs the same as a 10% miss on an expensive one.

## Approach

1. **Target:** trained on `log(SalePrice)` to fix the right skew (1.88 → 0.12) and match the competition metric
2. **Outliers:** removed two very large houses (Ids 524 and 1299) that were partial sales at low prices
3. **Missing values:** most "NA" values mean the house has no pool, garage, basement, etc., so they were filled with "None" or 0. LotFrontage was filled with the neighborhood median
4. **Feature engineering:** total square footage, total bathrooms, house age, quality × size interactions, yes/no flags, and ordinal quality scores
5. **Skew correction:** Box-Cox transform on 22 skewed numeric features (for the linear models)
6. **Models:** Lasso, ElasticNet, Ridge, Kernel Ridge, SVR, Gradient Boosting, HistGradientBoosting
7. **Validation:** 10-fold cross-validation with out-of-fold predictions
8. **Blending:** non-negative weights fitted on out-of-fold predictions, checked with a nested CV test

## Results

10-fold CV RMSE on log price (lower is better):

| Model | CV RMSE | Blend weight |
|---|---|---|
| Lasso | 0.1097 | 43% |
| ElasticNet | 0.1098 | 0% |
| SVR | 0.1114 | 21% |
| Ridge | 0.1116 | 0% |
| Gradient Boosting | 0.1118 | 36% |
| HistGradientBoosting | 0.1170 | 0% |
| Kernel Ridge | 0.1180 | 0% |
| **Blend** | **0.1061** | |

**Kaggle public leaderboard score: 0.12159**

The leaderboard score is higher than the CV score, which is normal. Part of the gap likely comes from one test house (Id 2550, see below).

## Key findings

- **Engineered features were the strongest.** `QualSF` (overall quality × total size) had a correlation of 0.883 with log price, higher than any original column.
- **Simple linear models beat gradient boosting.** After the log transform, most relationships with price are close to linear, so Lasso was the best single model.
- **Blending works because models make different mistakes.** ElasticNet's errors were 99.9% correlated with Lasso's, so it added nothing. Gradient Boosting's errors were the most different, so it got a large weight.
- **Unusual sales are hard to predict.** The biggest errors were family sales and partial sales of new homes. One test house (Id 2550) is a very large partial sale, just like the two removed outliers, so its prediction is probably too high.

## Streamlit app

**Live:** https://housepricesadvancedregression-97jeyfsjb5wmoqzjynf3a4.streamlit.app/

The app lets you enter a house's details (neighborhood, quality, size, rooms, garage, age) and returns:

- the predicted sale price
- a likely price range (±11%, based on the CV error)
- the price per square foot
- what each of the 3 blended models predicted

If an input doesn't make sense (for example, a remodel year before the build year), the app fixes it automatically and shows a short note instead of an error.

## How to run

1. Clone the repo:
   ```bash
   git clone https://github.com/Ameytillu/house_prices_advanced_regression.git
   cd house_prices_advanced_regression
   ```
2. Install the requirements (Python 3.13). The library versions are pinned to match the saved model:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the app locally** (uses the saved model in `models/`, no data download needed):
   ```bash
   streamlit run app.py
   ```
4. **Re-run the notebook** (optional): download `train.csv` and `test.csv` from the
   [competition data page](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data),
   put them in the `data/` folder, and run `house_prices_notebook.ipynb` from top to bottom.
   It writes `submission.csv` and saves a fresh model to `models/`.

## Project structure

```
house_prices_advanced_regression/
├── house_prices_notebook.ipynb     # full analysis, explained step by step
├── app.py                          # Streamlit app
├── features.py                     # prepares new houses the same way as the notebook
├── models/
│   └── house_price_model.joblib    # saved models, weights and preprocessing info
├── data/                           # put the Kaggle CSVs here (not tracked by git)
├── ML_Fundamentals_Study_Notes.pdf # study notes on the ML concepts and models used
├── requirements.txt                # pinned versions used by the app
└── README.md
```

## Tech stack

Python · pandas · NumPy · SciPy · scikit-learn · matplotlib · seaborn · Streamlit · joblib

## Next steps

- Tune hyperparameters with Optuna (a Lasso alpha of about 0.0004 already scores slightly better)
- Add LightGBM / XGBoost / CatBoost to the blend
- Move all cleaning inside the cross-validation pipeline for a fully leak-free CV score
- Try stacking with a meta-model instead of fixed blend weights
- Cap predictions for very large partial sales (like Id 2550)

## Data

Ames Housing dataset compiled by Dean De Cock, provided through the Kaggle competition.
The data files are not included in this repo; download them from Kaggle.

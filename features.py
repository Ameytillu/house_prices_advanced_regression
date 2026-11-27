"""Turns raw house data into model inputs, using the same steps as the notebook.

Used by app.py. The steps here must stay in sync with Steps 4-7 of
house_prices_notebook.ipynb.
"""
import numpy as np
import pandas as pd
from scipy.special import boxcox1p

NONE_COLS = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType",
             "GarageFinish", "GarageQual", "GarageCond", "BsmtQual", "BsmtCond",
             "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType"]
ZERO_COLS = ["GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
             "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]
QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
QUALITY_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual",
                "FireplaceQu", "GarageQual", "GarageCond"]
FINISH_MAP = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}


def clean_and_engineer(raw, art):
    """Steps 4-6: fill missing values, encode ratings, create new features."""
    df = raw.copy()

    for col in NONE_COLS:
        df[col] = df[col].fillna("None")
    for col in ZERO_COLS:
        df[col] = df[col].fillna(0)
    df["LotFrontage"] = df["LotFrontage"].fillna(
        df["Neighborhood"].map(art["lotfrontage_by_neighborhood"]))
    df["Functional"] = df["Functional"].fillna("Typ")
    for col, mode in art["fill_modes"].items():
        df[col] = df[col].fillna(mode)
    df = df.drop(columns=["Utilities", "Street", "PoolQC"])

    for col in QUALITY_COLS:
        df[col] = df[col].map(QUALITY_MAP).fillna(0)
    df["BsmtExposure"] = df["BsmtExposure"].map({"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4})
    df["BsmtFinType1"] = df["BsmtFinType1"].map(FINISH_MAP)
    df["BsmtFinType2"] = df["BsmtFinType2"].map(FINISH_MAP)
    df["GarageFinish"] = df["GarageFinish"].map({"None": 0, "Unf": 1, "RFn": 2, "Fin": 3})
    df["Functional"] = df["Functional"].map({"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3,
                                             "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7})
    df["CentralAir"] = (df["CentralAir"] == "Y").astype(int)

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = df["FullBath"] + 0.5 * df["HalfBath"] + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    df["TotalPorchSF"] = (df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
                          + df["ScreenPorch"] + df["WoodDeckSF"])
    df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["QualSF"] = df["OverallQual"] * df["TotalSF"]
    df["QualGrLiv"] = df["OverallQual"] * df["GrLivArea"]
    df["QualSum"] = df["OverallQual"] + df["ExterQual"] + df["KitchenQual"] + df["BsmtQual"]
    df["GarageScore"] = df["GarageArea"] * df["GarageQual"]
    df.loc[df["GarageYrBlt"] > 2010, "GarageYrBlt"] = df["YearBuilt"]
    for col in ["MSSubClass", "MoSold", "YrSold"]:
        df[col] = df[col].astype(str)
    return df


def to_model_inputs(df, art):
    """Step 7: skew fix + one-hot encoding, lined up with the training columns."""
    df_linear = df.copy()
    for col in art["skewed_cols"]:
        df_linear[col] = boxcox1p(df_linear[col].clip(lower=0), 0.15)
    X_lin = pd.get_dummies(df_linear).reindex(columns=art["linear_columns"], fill_value=0).astype(float)
    X_tree = pd.get_dummies(df).reindex(columns=art["tree_columns"], fill_value=0).astype(float)
    return X_lin.values, X_tree.values


def predict(raw, art):
    """Returns (blended prices in dollars, {model name: prices in dollars})."""
    X_lin, X_tree = to_model_inputs(clean_and_engineer(raw, art), art)
    blend_log = np.zeros(len(raw))
    per_model = {}
    for name, model in art["models"].items():
        X = X_lin if art["model_kinds"][name] == "linear" else X_tree
        log_pred = model.predict(X)
        per_model[name] = np.expm1(log_pred)
        blend_log += art["weights"][name] * log_pred
    return np.expm1(blend_log), per_model


def make_house(art, **inputs):
    """Builds one raw house row: starts from a typical house, then applies the
    user's inputs and keeps related columns consistent."""
    house = dict(art["defaults"])
    house.update(inputs)

    # Living area = 1st floor + 2nd floor
    house["GrLivArea"] = house["1stFlrSF"] + house["2ndFlrSF"] + (house.get("LowQualFinSF") or 0)
    if house["2ndFlrSF"] > 0:
        house["HouseStyle"], house["MSSubClass"] = "2Story", 60
    else:
        house["HouseStyle"], house["MSSubClass"] = "1Story", 20

    # Lot frontage gets filled from the neighborhood median
    house["LotFrontage"] = None

    # Basement
    if house["TotalBsmtSF"] == 0:
        for col in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            house[col] = None
        house.update(BsmtFinSF1=0, BsmtFinSF2=0, BsmtUnfSF=0, BsmtFullBath=0, BsmtHalfBath=0)
    else:
        finished = min(house.pop("BsmtFinishedSF", 0), house["TotalBsmtSF"])
        house["BsmtFinSF1"], house["BsmtFinSF2"] = finished, 0
        house["BsmtUnfSF"] = house["TotalBsmtSF"] - finished
        house["BsmtFinType1"] = "GLQ" if finished > 0 else "Unf"
        house["BsmtFinType2"] = "Unf"
        house["BsmtCond"] = house.get("BsmtCond") or "TA"
        house["BsmtExposure"] = house.get("BsmtExposure") or "No"
    house.pop("BsmtFinishedSF", None)

    # Garage
    if house["GarageCars"] == 0:
        for col in ["GarageType", "GarageFinish", "GarageQual", "GarageCond", "GarageYrBlt"]:
            house[col] = None
        house["GarageArea"] = 0
    else:
        house["GarageYrBlt"] = house["YearBuilt"]
        house["GarageType"] = house.get("GarageType") or "Attchd"

    # Fireplace
    house["FireplaceQu"] = None if house["Fireplaces"] == 0 else (house.get("FireplaceQu") or "Gd")

    # Brand-new houses in this dataset are usually sold as "New" / "Partial"
    if house["YearBuilt"] == house["YrSold"] and house.get("SaleCondition") == "Partial":
        house["SaleType"] = "New"

    row = pd.DataFrame([house])
    # Keep number columns as numbers (None would otherwise turn them into text columns)
    for col, default in art["defaults"].items():
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            row[col] = pd.to_numeric(row[col], errors="coerce")
    return row

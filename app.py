"""Streamlit app: predict a house's sale price in Ames, Iowa.

Run from the project folder:  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import sklearn
import streamlit as st

from features import make_house, predict

MODEL_PATH = Path(__file__).parent / "models" / "house_price_model.joblib"

NEIGHBORHOOD_NAMES = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
    "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
    "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights", "NWAmes": "Northwest Ames", "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State University", "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook",
    "Timber": "Timberland", "Veenker": "Veenker",
}
QUALITY_OPTIONS = {"Excellent": "Ex", "Good": "Gd", "Typical / Average": "TA", "Fair": "Fa", "Poor": "Po"}
SALE_OPTIONS = {"Normal sale": "Normal", "New home (not finished when assessed)": "Partial",
                "Abnormal (foreclosure, short sale)": "Abnorml", "Sale between family": "Family"}


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Ames House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 Ames House Price Predictor")
st.write("Estimate the sale price of a house in Ames, Iowa. The model is a blend of Lasso, "
         "Gradient Boosting and SVR, trained on 1,458 house sales from 2006 to 2010.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run the notebook first so it creates "
             "`models/house_price_model.joblib`.")
    st.stop()

art = load_artifacts()
if art["sklearn_version"] != sklearn.__version__:
    st.warning(f"The model was saved with scikit-learn {art['sklearn_version']}, but this app is "
               f"running {sklearn.__version__}. Predictions may be off. Install the same version.")

# ---------------- Inputs ----------------
with st.form("house_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Location & quality")
        neighborhood = st.selectbox(
            "Neighborhood", art["neighborhoods"],
            index=art["neighborhoods"].index("NAmes"),
            format_func=lambda code: NEIGHBORHOOD_NAMES.get(code, code))
        overall_qual = st.slider("Overall quality (1 = very poor, 10 = excellent)", 1, 10, 6)
        overall_cond = st.slider("Overall condition (1 = very poor, 10 = excellent)", 1, 10, 5)
        exter_qual = st.selectbox("Exterior quality", list(QUALITY_OPTIONS), index=2)
        kitchen_qual = st.selectbox("Kitchen quality", list(QUALITY_OPTIONS), index=2)
        central_air = st.checkbox("Central air conditioning", value=True)

    with col2:
        st.subheader("Size")
        first_flr = st.number_input("1st floor area (sq ft)", 300, 5000, 1100, step=50)
        second_flr = st.number_input("2nd floor area (sq ft, 0 if none)", 0, 3000, 0, step=50)
        bsmt_total = st.number_input("Basement area (sq ft, 0 if none)", 0, 6000, 1000, step=50)
        bsmt_finished = st.number_input("Finished basement area (sq ft)", 0, 6000, 400, step=50)
        bsmt_qual = st.selectbox("Basement quality (ceiling height)", list(QUALITY_OPTIONS), index=2)
        lot_area = st.number_input("Lot size (sq ft)", 1000, 100000, 9500, step=500)

    with col3:
        st.subheader("Rooms & extras")
        full_bath = st.number_input("Full bathrooms", 0, 4, 2)
        half_bath = st.number_input("Half bathrooms", 0, 3, 0)
        bsmt_full_bath = st.number_input("Basement full bathrooms", 0, 3, 0)
        bedrooms = st.number_input("Bedrooms (above ground)", 0, 8, 3)
        total_rooms = st.number_input("Total rooms above ground (no bathrooms)", 2, 14, 6)
        fireplaces = st.number_input("Fireplaces", 0, 3, 0)
        garage_cars = st.number_input("Garage size (cars, 0 if none)", 0, 4, 2)
        garage_area = st.number_input("Garage area (sq ft)", 0, 1500, 480, step=20)

    st.subheader("Age & sale")
    c1, c2, c3, c4 = st.columns(4)
    year_built = c1.number_input("Year built", 1872, 2010, 1975)
    year_remod = c2.number_input("Year remodeled (same as built if never)", 1872, 2010, 1975)
    year_sold = c3.selectbox("Year sold", [2006, 2007, 2008, 2009, 2010], index=4)
    sale_condition = c4.selectbox("Sale type", list(SALE_OPTIONS))

    submitted = st.form_submit_button("Predict price", type="primary", use_container_width=True)

# ---------------- Prediction ----------------
if submitted:
    problems = []
    if year_remod < year_built:
        problems.append("Remodel year can't be before the year built.")
    if year_built > year_sold:
        problems.append("The house can't be built after it was sold.")
    if bsmt_finished > bsmt_total:
        problems.append("Finished basement area can't be bigger than the total basement area.")
    if garage_cars > 0 and garage_area == 0:
        problems.append("Garage area should be more than 0 if the garage holds cars.")
    if problems:
        for p in problems:
            st.error(p)
        st.stop()

    house = make_house(
        art,
        Neighborhood=neighborhood,
        OverallQual=overall_qual,
        OverallCond=overall_cond,
        ExterQual=QUALITY_OPTIONS[exter_qual],
        KitchenQual=QUALITY_OPTIONS[kitchen_qual],
        BsmtQual=QUALITY_OPTIONS[bsmt_qual],
        CentralAir="Y" if central_air else "N",
        **{"1stFlrSF": first_flr, "2ndFlrSF": second_flr},
        TotalBsmtSF=bsmt_total,
        BsmtFinishedSF=bsmt_finished,
        LotArea=lot_area,
        FullBath=full_bath,
        HalfBath=half_bath,
        BsmtFullBath=bsmt_full_bath,
        BedroomAbvGr=bedrooms,
        TotRmsAbvGrd=total_rooms,
        Fireplaces=fireplaces,
        GarageCars=garage_cars,
        GarageArea=garage_area if garage_cars > 0 else 0,
        YearBuilt=year_built,
        YearRemodAdd=year_remod,
        YrSold=year_sold,
        SaleCondition=SALE_OPTIONS[sale_condition],
    )

    price, per_model = predict(house, art)
    price = float(price[0])

    # Typical error of the model is about exp(0.106) - 1 = ~11%
    error = np.exp(art["cv_rmse"]) - 1
    low, high = price / (1 + error), price * (1 + error)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted sale price", f"${price:,.0f}")
    m2.metric("Likely range", f"${low:,.0f} – ${high:,.0f}")
    m3.metric("Price per sq ft (living area)", f"${price / (first_flr + second_flr):,.0f}")

    st.caption(f"The range is based on the model's typical error in cross-validation "
               f"(about ±{error:.0%}).")

    with st.expander("How each model voted"):
        for name, preds in per_model.items():
            st.write(f"**{name}** (weight {art['weights'][name]:.0%}): ${float(preds[0]):,.0f}")

    if first_flr + second_flr > 4000 and SALE_OPTIONS[sale_condition] == "Partial":
        st.warning("Very large homes sold as partial sales were rare in the training data, and "
                   "some sold far below what their size suggests. Treat this estimate with caution.")

st.divider()
st.caption("Data: Ames Housing dataset (Dean De Cock) via the Kaggle competition "
           "House Prices - Advanced Regression Techniques. Prices are 2006–2010 values.")

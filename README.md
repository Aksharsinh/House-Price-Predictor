# House Price Predictor (Streamlit)

A simple Streamlit app that predicts house prices using a pre-trained
scikit-learn Linear Regression model (`mv_lr.pkl`), trained on
`House_Price.csv` (features: area, bedrooms, bathrooms, age, location_score).

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Make sure `House_Price.csv` and `mv_lr.pkl` are in the same folder as `app.py`
(they already are).

## Features

- **Predict** — sliders for area, bedrooms, bathrooms, age, and location
  score, with an instant predicted price and a chart showing where it falls
  relative to the training data.
- **Explore Data** — raw data table, feature-vs-price scatter plots, and a
  correlation heatmap.
- **About Model** — model coefficients, R² / MAE on the training set, and an
  actual-vs-predicted plot.

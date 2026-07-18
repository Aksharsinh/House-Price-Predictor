import pickle
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# ---------- Page config ----------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

# ---------- Load model & data ----------
@st.cache_resource
def load_model():
    with open("mv_lr.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("House_Price.csv")

model = load_model()
df = load_data()

FEATURES = ["area", "bedrooms", "bathrooms", "age", "location_score"]

# ---------- Sidebar ----------
st.sidebar.title("🏠 House Price Predictor")
page = st.sidebar.radio("Navigate", ["Predict", "Explore Data", "About Model"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "Powered by a Linear Regression model trained on historical house sale data."
)

# ==========================================================
# PAGE 1 — PREDICT
# ==========================================================
if page == "Predict":
    st.title("🏠 House Price Prediction")
    st.write(
        "Enter the property details below and get an instant price estimate "
        "from the trained regression model."
    )

    col1, col2 = st.columns(2)

    with col1:
        area = st.slider(
            "Area (sq ft)",
            min_value=int(df.area.min()),
            max_value=int(df.area.max()),
            value=int(df.area.median()),
            step=10,
        )
        bedrooms = st.slider(
            "Bedrooms",
            min_value=int(df.bedrooms.min()),
            max_value=int(df.bedrooms.max()),
            value=int(df.bedrooms.median()),
        )
        bathrooms = st.slider(
            "Bathrooms",
            min_value=int(df.bathrooms.min()),
            max_value=int(df.bathrooms.max()),
            value=int(df.bathrooms.median()),
        )

    with col2:
        age = st.slider(
            "Age of Property (years)",
            min_value=int(df.age.min()),
            max_value=int(df.age.max()),
            value=int(df.age.median()),
        )
        location_score = st.slider(
            "Location Score (1 = worst, 10 = best)",
            min_value=int(df.location_score.min()),
            max_value=int(df.location_score.max()),
            value=int(df.location_score.median()),
        )

    st.markdown("---")

    input_df = pd.DataFrame(
        [[area, bedrooms, bathrooms, age, location_score]], columns=FEATURES
    )

    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        prediction = model.predict(input_df)[0]
        prediction = max(prediction, 0)

        st.success("Prediction complete!")
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Price", f"${prediction:,.2f}k")
        m2.metric("Price per sq ft", f"${(prediction / area) * 1000:,.2f}")
        m3.metric("Dataset Avg Price", f"${df.price.mean():,.2f}k")

        # Show input summary
        with st.expander("See input summary"):
            st.dataframe(input_df, use_container_width=True)

        # Where this house sits relative to the dataset
        fig = px.histogram(df, x="price", nbins=40, title="Where does this house fall?")
        fig.add_vline(x=prediction, line_color="red", line_width=3,
                      annotation_text="Your house", annotation_position="top")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Adjust the sliders and click **Predict Price**.")

# ==========================================================
# PAGE 2 — EXPLORE DATA
# ==========================================================
elif page == "Explore Data":
    st.title("📊 Explore the Training Data")

    st.dataframe(df, use_container_width=True, height=300)

    c1, c2 = st.columns(2)
    with c1:
        feature = st.selectbox("Feature vs Price", FEATURES)
        fig = px.scatter(
            df, x=feature, y="price",
            title=f"{feature} vs price", opacity=0.6
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig2 = px.imshow(
            df.corr(numeric_only=True), text_auto=".2f", aspect="auto",
            title="Correlation Heatmap", color_continuous_scale="RdBu_r"
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# ==========================================================
# PAGE 3 — ABOUT MODEL
# ==========================================================
else:
    st.title("ℹ️ About the Model")
    st.write(
        "This app uses a **Linear Regression** model (scikit-learn) trained on "
        f"{len(df)} historical house records to predict price from 5 features."
    )

    coef_df = pd.DataFrame(
        {"Feature": FEATURES, "Coefficient": model.coef_}
    ).sort_values("Coefficient", key=abs, ascending=False)

    st.subheader("Model Coefficients")
    st.dataframe(coef_df, use_container_width=True, hide_index=True)
    st.caption(f"Intercept: {model.intercept_:.3f}")

    fig = px.bar(
        coef_df, x="Feature", y="Coefficient", color="Coefficient",
        color_continuous_scale="RdBu_r", title="Feature Impact on Price"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Fit on Training Data")
    preds = model.predict(df[FEATURES])
    r2 = 1 - ((df.price - preds) ** 2).sum() / ((df.price - df.price.mean()) ** 2).sum()
    mae = (df.price - preds).abs().mean()
    c1, c2 = st.columns(2)
    c1.metric("R² Score", f"{r2:.3f}")
    c2.metric("Mean Absolute Error", f"{mae:,.2f}")

    fig2 = px.scatter(
        x=df.price, y=preds, labels={"x": "Actual Price", "y": "Predicted Price"},
        title="Actual vs Predicted Price", opacity=0.6
    )
    fig2.add_shape(
        type="line", x0=df.price.min(), y0=df.price.min(),
        x1=df.price.max(), y1=df.price.max(), line=dict(color="red", dash="dash")
    )
    st.plotly_chart(fig2, use_container_width=True)
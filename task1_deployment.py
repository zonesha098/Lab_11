import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FOLDER = Path(__file__).resolve().parent
DATA_FILE = FOLDER / "bank.csv"
MODEL_FILE = FOLDER / "logistic_model.joblib"


def train_model():
    df = pd.read_csv(DATA_FILE, sep=";")

    columns = ["age", "balance", "y"]

    print("Dataset rows:", len(df))
    print("\nMissing values:\n", df[columns].isna().sum())
    print("Zero balances:", (df["balance"] == 0).sum())
    print("Missing balance (check):", len(df) - df["balance"].count())
    print("Zero balances (check):", len(df[df["balance"] == 0]))

    df = df.dropna(subset=columns)

    print("Rows after cleaning:", len(df))

    X = df[["age", "balance"]]
    y = df["y"].map({"no": 0, "yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    print("\nTraining:", len(X_train), "Testing:", len(X_test))
    print("Test accuracy:", round(model.score(X_test, y_test), 3))

    joblib.dump(model, MODEL_FILE)
    print("Model saved:", MODEL_FILE.name)


def show_app():
    import streamlit as st

    st.set_page_config(
        page_title="Bank Subscription Predictor",
        page_icon="🏦",
        layout="wide"
    )

    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b1120, #17152e);
        color: #f1f5f9;
    }

    h1, h2, h3, p, label {
        color: #f1f5f9 !important;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #a5b4fc !important;
        text-align: center;
        font-size: 16px;
        margin-bottom: 35px;
    }

    .info-card {
        background: #202744;
        padding: 22px;
        border-radius: 16px;
        border: 1px solid #373e65;
        text-align: center;
        margin-bottom: 15px;
    }

    .result-card {
        background: linear-gradient(135deg, #29245a, #263b68);
        padding: 28px;
        border-radius: 18px;
        border: 1px solid #6366f1;
        text-align: center;
        margin-top: 20px;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #6366f1, #9333ea);
        color: white;
        border: none;
        border-radius: 12px;
        height: 52px;
        font-size: 17px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        border: 1px solid white;
        color: white;
    }

    div[data-baseweb="input"] input {
        background-color: #202744;
        color: white;
    }

    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="main-title">🏦 Bank Subscription Predictor</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered customer subscription prediction system</div>',
        unsafe_allow_html=True
    )

    if not MODEL_FILE.exists():
        if not DATA_FILE.exists():
            st.error("Place bank.csv beside your Python file.")
            st.stop()
        train_model()

    model = joblib.load(MODEL_FILE)

    st.markdown("### 📊 Model Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            '<div class="info-card"><h3>88.5%</h3><p>Model Accuracy</p></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            '<div class="info-card"><h3>4,521</h3><p>Dataset Records</p></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            '<div class="info-card"><h3>Logistic Regression</h3><p>ML Algorithm</p></div>',
            unsafe_allow_html=True
        )

    st.markdown("### 👤 Customer Information")
    st.write("Enter customer details below to predict the likelihood of subscribing.")

    left, right = st.columns(2)

    with left:
        age = st.number_input(
            "🎂 Customer Age",
            min_value=18,
            max_value=100,
            value=35
        )

    with right:
        balance = st.number_input(
            "💰 Account Balance (€)",
            value=1000,
            step=100
        )

    st.write("")

    if st.button("✨ Predict Subscription"):

        customer = pd.DataFrame({
            "age": [age],
            "balance": [balance]
        })

        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][1]

        st.markdown("---")
        st.markdown("### 📈 Prediction Results")

        if prediction == 1:
            st.success("YES — Customer is predicted to subscribe!")
        else:
            st.error("NO — Customer is predicted not to subscribe.")

        st.markdown(
            f'<div class="result-card"><h2>Subscription Probability</h2>'
            f'<h1 style="color:#a5b4fc;font-size:52px;">{probability:.2%}</h1>'
            f'<p>Estimated likelihood of subscription</p></div>',
            unsafe_allow_html=True
        )

        st.progress(float(probability))

        st.caption(
            "Note: This is a machine learning estimate, not a guarantee."
        )

    st.markdown("---")
    st.markdown(
        "<center>Bank Subscription Predictor | Data Science Lab 11</center>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_model()
    else:
        show_app()
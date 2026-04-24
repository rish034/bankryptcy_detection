import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import roc_auc_score

import pickle

# Load model
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("models/features.pkl", "rb") as f:
    feature_names = pickle.load(f)

# Load Ridge
with open("models/ridge.pkl", "rb") as f:
    model_ridge = pickle.load(f)

# Load Lasso
with open("models/lasso.pkl", "rb") as f:
    model_lasso = pickle.load(f)

#Load Dataset
df = pd.read_csv("data/data.csv")

X = df[feature_names]
y = df['Bankrupt?']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_test_scaled = scaler.transform(X_test)

st.set_page_config(page_title="Bankruptcy Risk Dashboard", layout="wide")

st.title("📊 Bankruptcy Risk Prediction Dashboard")
st.markdown("Analyze financial risk and predict probability of bankruptcy")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Model Performance Comparison")

    # Replace these with your actual computed scores
    models = ['Logistic', 'Ridge', 'Lasso']
    auc_scores = [
        roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:,1]),
        roc_auc_score(y_test, model_ridge.predict_proba(X_test_scaled)[:,1]),
        roc_auc_score(y_test, model_lasso.predict_proba(X_test_scaled)[:,1])
    ]

    plt.figure()
    plt.bar(models, auc_scores)
    plt.ylabel("ROC-AUC Score")
    plt.title("Model Comparison")

    for i, v in enumerate(auc_scores):
        plt.text(i, v + 0.01, f"{v:.2f}", ha='center')

    st.pyplot(plt)

with col2:
    st.subheader("Risk Distribution")

    probs = model.predict_proba(X_test_scaled)[:,1]

    def risk_bucket(p):
        if p < 0.2:
            return "Low"
        elif p < 0.5:
            return "Medium"
        else:
            return "High"

    risk_categories = pd.Series(probs).apply(risk_bucket)

    counts = risk_categories.value_counts()

    plt.figure()
    plt.bar(counts.index, counts.values)
    plt.ylabel("Number of Firms")
    plt.title("Risk Bucket Distribution")

    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha='center')

    st.pyplot(plt)

st.subheader("Key Drivers of Bankruptcy Risk")

coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
})

coef_df['Abs'] = coef_df['Coefficient'].abs()
coef_df = coef_df.sort_values(by='Abs', ascending=True)

plt.figure(figsize=(16,24))
plt.barh(coef_df['Feature'], coef_df['Coefficient'])

plt.xlabel("Impact on Bankruptcy Risk")
plt.title("Feature Importance")

for index, value in enumerate(coef_df['Coefficient']):
    plt.text(value, index, f"{value:.2f}")

st.pyplot(plt)


st.header("🔍 Predict Risk for a New Company")

input_data = []

for col in X.columns[:5]:  # keep it manageable
    val = st.number_input(f"{col}", value=float(X[col].mean()))
    input_data.append(val)

# fill rest with mean values
remaining = list(X.columns[5:])
for col in remaining:
    input_data.append(X[col].mean())

input_array = np.array(input_data).reshape(1, -1)
input_scaled = scaler.transform(input_array)

prob = model.predict_proba(input_scaled)[0][1]

st.subheader(f"Bankruptcy Probability: {prob:.2f}")

if prob < 0.2:
    st.success("Low Risk")
elif prob < 0.5:
    st.warning("Medium Risk")
else:
    st.error("High Risk")

st.metric("ROC-AUC (Best Model)", round(max(auc_scores), 2))

st.markdown("---")


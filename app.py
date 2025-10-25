import streamlit as st
import pandas as pd
import joblib

st.title("🏬 Mall Customer Segmentation Predictor")

# Load Assets
clf = joblib.load("customer_cluster_model.pkl")
scaler = joblib.load("scaler.pkl")
cluster_profile = joblib.load("cluster_profile.pkl")


# Cluster label names
cluster_labels = {
    0: "Careful Customer",
    1: "Standard Customer",
    2: "Target Customer",
    3: "High-Value Customer",
    4: "Low-Spending Customer"
}

# Inputs
age = st.number_input("Age", min_value=1, max_value=100, value=30)
income = st.number_input("Annual Income (k$)", min_value=1, max_value=500, value=70)
spending = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=60)

# Predict button
if st.button("Predict Cluster"):
    new_customer = pd.DataFrame([{
        "Age": age,
        "Annual Income (k$)": income,
        "Spending Score (1-100)": spending
    }])

    new_scaled = scaler.transform(new_customer)
    cluster_label = clf.predict(new_scaled)[0]

    st.success(f"✅ The customer belongs to: {cluster_labels[cluster_label]} (Cluster {cluster_label})")




    cluster_data = cluster_profile.loc[[cluster_label]]  # keep as DataFrame
    cluster_data.index = [cluster_labels[cluster_label]]  # rename display index

    st.subheader("Cluster Profile (Average Values)")
    st.dataframe(cluster_data.style.format("{:.2f}"))


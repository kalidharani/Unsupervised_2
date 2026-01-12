import streamlit as st
import numpy as np
import joblib

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Wine Clustering using DBSCAN",
    page_icon="🍷",
    layout="centered"
)

st.title("🍷 Wine Clustering App (DBSCAN)")
st.write(
    "This application uses a **DBSCAN clustering model** trained on wine data. "
    "Enter wine chemical properties to identify the cluster."
)

# -------------------------------
# Load PKL File
# -------------------------------
data = joblib.load("dbscan_wine_clustering_model.pkl")

scaler = data["scaler"]
dbscan_model = data["dbscan_model"]

# -------------------------------
# User Inputs (Wine Features)
# -------------------------------
st.subheader("Enter Wine Features")

alcohol = st.number_input("Alcohol", value=13.0)
malic_acid = st.number_input("Malic Acid", value=2.0)
ash = st.number_input("Ash", value=2.3)
alcalinity = st.number_input("Alcalinity of Ash", value=19.0)
magnesium = st.number_input("Magnesium", value=100.0)
phenols = st.number_input("Total Phenols", value=2.5)
flavanoids = st.number_input("Flavanoids", value=2.0)
nonflavanoid = st.number_input("Nonflavanoid Phenols", value=0.3)
proanthocyanins = st.number_input("Proanthocyanins", value=1.5)
color_intensity = st.number_input("Color Intensity", value=5.0)
hue = st.number_input("Hue", value=1.0)
od = st.number_input("OD280/OD315", value=3.0)
proline = st.number_input("Proline", value=750.0)

# -------------------------------
# Prepare Input
# -------------------------------
input_data = np.array([[ 
    alcohol, malic_acid, ash, alcalinity, magnesium,
    phenols, flavanoids, nonflavanoid, proanthocyanins,
    color_intensity, hue, od, proline
]])

# -------------------------------
# Prediction (Clustering)
# -------------------------------
if st.button("Find Cluster"):
    scaled_data = scaler.transform(input_data)
    cluster = dbscan_model.fit_predict(scaled_data)[0]

    if cluster == -1:
        st.warning("⚠️ This wine is classified as **Noise (Outlier)**")
    else:
        st.success(f"✅ This wine belongs to **Cluster {cluster}**")

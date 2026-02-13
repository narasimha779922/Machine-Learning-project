import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Car Price Prediction Dashboard",
    page_icon="🚗",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f4f6f9;
}
.main-title {
    font-size: 45px;
    font-weight: bold;
    color: #ffffff;
    text-align: center;
}
.sub-title {
    text-align: center;
    color: #eaeaea;
}
.header-box {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    padding: 25px;
    border-radius: 15px;
}
.result-box {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 0px 15px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
# scaler = pickle.load(open("scaler.pkl", "rb"))  # If you used scaling

# ---------------- HEADER ----------------
st.markdown("""
<div class="header-box">
    <div class="main-title">🚗 Car Price Prediction</div>
    <div class="sub-title">Machine Learning Dashboard using Streamlit</div>
</div>
""", unsafe_allow_html=True)

st.write("")

# ---------------- SIDEBAR ----------------
st.sidebar.header("🔧 Car Details")

year = st.sidebar.slider("Manufacturing Year", 2000, 2024, 2018)
present_price = st.sidebar.slider("Showroom Price (₹ Lakhs)", 1.0, 30.0, 5.0)
kms_driven = st.sidebar.slider("Kilometers Driven", 500, 200000, 30000)
owners = st.sidebar.selectbox("Number of Owners", [0, 1, 2, 3])
fuel_type = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.sidebar.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])

# ---------------- ENCODING ----------------
fuel_map = {"Petrol": 0, "Diesel": 1, "CNG": 2}
seller_map = {"Dealer": 0, "Individual": 1}
trans_map = {"Manual": 0, "Automatic": 1}

fuel_type = fuel_map[fuel_type]
seller_type = seller_map[seller_type]
transmission = trans_map[transmission]

# ---------------- INPUT DATA ----------------
input_data = np.array([[year, present_price, kms_driven,
                         fuel_type, seller_type, transmission, owners]])

# input_data = scaler.transform(input_data)  # If scaling used

# ---------------- MAIN SECTION ----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Input Summary")
    df = pd.DataFrame(input_data, columns=[
        "Year", "Present Price", "Kms Driven",
        "Fuel Type", "Seller Type", "Transmission", "Owners"
    ])
    st.dataframe(df, use_container_width=True)

with col2:
    st.subheader("💰 Predicted Price")
    if st.button("Predict Car Price 🚀"):
        prediction = model.predict(input_data)[0]
        st.markdown(f"""
        <div class="result-box">
            <h2 style="color:#dd2476;">₹ {prediction:.2f} Lakhs</h2>
            <p>Estimated resale value of the car</p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- FEATURE IMPORTANCE ----------------
st.write("")
st.subheader("📈 Feature Importance")

if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_
    features = df.columns

    fig, ax = plt.subplots()
    ax.barh(features, importance, color="#dd2476")
    ax.set_title("Feature Importance")
    st.pyplot(fig)
else:
    st.info("Feature importance not available for this model.")

# ---------------- FOOTER ----------------
st.markdown("""
---
👨‍💻 **Developed using Streamlit & Machine Learning**  
✨ Designed for academic & portfolio projects                                                                                                    
👨‍💻 Devleoped By Narasimha
""")

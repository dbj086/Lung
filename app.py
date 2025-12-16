import os
import pickle
import numpy as np
import streamlit as st

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="LungAI • Disease Prediction",
    page_icon="🫁",
    layout="centered"
)

# ==================================================
# FUTURISTIC + HIGH CONTRAST CSS
# ==================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    color: #ffffff !important;
}

.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Glass container */
.glass {
    background: rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(14px);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.4);
    border: 1px solid rgba(255,255,255,0.2);
}

/* Title */
.title {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(90deg, #00f5ff, #00ff87);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 16px;
    color: #e0e0e0;
    margin-bottom: 25px;
}

/* Labels */
label {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* Button */
.stButton > button {
    width: 100%;
    padding: 14px;
    font-size: 18px;
    font-weight: 600;
    border-radius: 16px;
    background: linear-gradient(90deg, #00f5ff, #00ff87);
    color: black;
    border: none;
    margin-top: 15px;
    transition: 0.3s ease;
}

.stButton > button:hover {
    transform: scale(1.03);
    box-shadow: 0 0 30px rgba(0,255,200,0.6);
}

/* Result boxes */
.success-box {
    background: rgba(0, 255, 135, 0.2);
    border-left: 6px solid #00ff87;
    padding: 18px;
    border-radius: 16px;
    margin-top: 20px;
    font-size: 17px;
}

.danger-box {
    background: rgba(255, 77, 77, 0.2);
    border-left: 6px solid #ff4d4d;
    padding: 18px;
    border-radius: 16px;
    margin-top: 20px;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL SAFELY
# ==================================================
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model.pkl")

    if not os.path.exists(model_path):
        st.error("❌ model.pkl not found. Rename your model file correctly.")
        st.stop()

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    return model


model = load_model()

# ==================================================
# HEADER
# ==================================================
st.markdown('<div class="title">🫁 LungAI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Lung Disease Prediction System</div>', unsafe_allow_html=True)

# ==================================================
# INPUT FORM (15 FEATURES)
# ==================================================
st.markdown('<div class="glass">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 45)
    gender = st.selectbox("Gender", ["Male", "Female"])
    smoking = st.selectbox("Smoking", ["No", "Yes"])
    yellow_fingers = st.selectbox("Yellow Fingers", ["No", "Yes"])
    anxiety = st.selectbox("Anxiety", ["No", "Yes"])
    peer_pressure = st.selectbox("Peer Pressure", ["No", "Yes"])
    chronic_disease = st.selectbox("Chronic Disease", ["No", "Yes"])
    fatigue = st.selectbox("Fatigue", ["No", "Yes"])

with col2:
    allergy = st.selectbox("Allergy", ["No", "Yes"])
    wheezing = st.selectbox("Wheezing", ["No", "Yes"])
    alcohol = st.selectbox("Alcohol Consuming", ["No", "Yes"])
    coughing = st.selectbox("Coughing", ["No", "Yes"])
    shortness_of_breath = st.selectbox("Shortness of Breath", ["No", "Yes"])
    swallowing_difficulty = st.selectbox("Swallowing Difficulty", ["No", "Yes"])
    chest_pain = st.selectbox("Chest Pain", ["No", "Yes"])

st.markdown('</div>', unsafe_allow_html=True)

# ==================================================
# FEATURE ENCODING
# ==================================================
def enc(x):
    return 1 if x == "Yes" else 0

gender_val = 1 if gender == "Male" else 0

features = np.array([[
    age,
    gender_val,
    enc(smoking),
    enc(yellow_fingers),
    enc(anxiety),
    enc(peer_pressure),
    enc(chronic_disease),
    enc(fatigue),
    enc(allergy),
    enc(wheezing),
    enc(alcohol),
    enc(coughing),
    enc(shortness_of_breath),
    enc(swallowing_difficulty),
    enc(chest_pain)
]])

# ==================================================
# PREDICTION
# ==================================================
if st.button("🔍 Predict Disease Risk"):
    with st.spinner("Analyzing patient data..."):
        prediction = model.predict(features)

    # LinearRegression output handling
    if prediction[0] >= 0.5:
        st.markdown(
            '<div class="danger-box">⚠️ <b>High Risk Detected</b><br>Please consult a medical professional.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="success-box">✅ <b>Low Risk Detected</b><br>No immediate lung disease risk.</div>',
            unsafe_allow_html=True
        )

# ==================================================
# FOOTER
# ==================================================
st.markdown("<br><center style='color:#cccccc'>Powered by Machine Learning & Streamlit</center>", unsafe_allow_html=True)

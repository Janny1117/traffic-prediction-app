# =============================================================================
# Traffic Congestion Prediction - Streamlit App (SIMPLIFIED WEATHER VERSION)
# Model     : XGBoost (xgboost.pkl)
# Features  : 25 (mobility + simulated weather)
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Malaysia Traffic Congestion Predictor",
    page_icon="🚦",
    layout="centered",
)

# ── Load model ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "model", "xgboost.pkl"))
    features = joblib.load(os.path.join(BASE_DIR, "model", "feature_list.pkl"))
    return model, features

model, FEATURES = load_artifacts()

# ── Constants ────────────────────────────────────────────────────────────────
LEVEL_INFO = {
    0: ("🟢", "Level 1 — Free Flow", "Traffic is moving smoothly."),
    1: ("🔵", "Level 2 — Light Congestion", "Minor delays."),
    2: ("🟡", "Level 3 — Moderate Congestion", "Noticeable congestion."),
    3: ("🟠", "Level 4 — Heavy Congestion", "Severe delays."),
    4: ("🔴", "Level 5 — Standstill", "Road almost stopped."),
}

ROAD_TYPE_MAP = {
    "Street": 1,
    "Primary Street": 2,
    "Ramp": 4,
    "Major Highway": 6,
    "Secondary Street": 7,
    "Private Road": 17,
}

CITY_MAP = {
    "Melaka": 0,
    "Ayer Keroh": 1,
    "Tanjong Kling": 2,
    "Sungai Udang": 3,
}

# ── WEATHER SIMULATION ───────────────────────────────────────────────────────
def get_weather(option):
    if option == "☀️ Sunny":
        return 32, 24, 60, 0, 8, 1012, 0
    elif option == "🌦️ Light Rain":
        return 29, 25, 75, 1.5, 10, 1009, 1
    elif option == "🌧️ Medium Rain":
        return 27, 25, 85, 5, 12, 1006, 1
    else:  # Heavy Rain
        return 26, 25, 95, 15, 18, 1002, 1

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🚦 Malaysia Traffic Congestion Predictor")
st.markdown("Predict congestion level (1 = Free Flow → 5 = Standstill)")
st.divider()

# ── Inputs ────────────────────────────────────────────────────────────────────
st.subheader("📍 Input Settings")

city = st.selectbox("City", list(CITY_MAP.keys()))
road_type = st.selectbox("Road Type", list(ROAD_TYPE_MAP.keys()))

speed_kmh = st.slider("Speed (km/h)", 0.0, 120.0, 20.0)
delay_sec = st.slider("Delay (sec)", 0, 3000, 120)
hour = st.slider("Hour", 0, 23, 8)

weather_option = st.selectbox(
    "Weather Condition",
    ["☀️ Sunny", "🌦️ Light Rain", "🌧️ Medium Rain", "⛈️ Heavy Rain"]
)

# ── WEATHER VALUES ───────────────────────────────────────────────────────────
temp, dwpt, rhum, prcp, wspd, pres, is_raining = get_weather(weather_option)

# ── Derived features ──────────────────────────────────────────────────────────
length_m = 487
alert_count = 10
confidence = 0.8
reliability = 6.5
drivers_count = 0
regular_speed_kmh = speed_kmh + 15

day_of_week = datetime.now().weekday()
is_weekend = 1 if day_of_week >= 5 else 0
is_peak_hour = 1 if hour in [7,8,9,17,18,19] else 0

delay_per_meter = delay_sec / (length_m + 1)
congestion_intensity = delay_sec * length_m

# ── BUILD FEATURES ────────────────────────────────────────────────────────────
features = {
    "city": CITY_MAP[city],
    "road_type": ROAD_TYPE_MAP[road_type],
    "speed_kmh": speed_kmh,
    "delay_sec": delay_sec,
    "length_m": length_m,
    "alert_count": alert_count,
    "confidence": confidence,
    "reliability": reliability,
    "drivers_count": drivers_count,
    "regular_speed_kmh": regular_speed_kmh,
    "hour": hour,
    "day_of_week": day_of_week,
    "is_weekend": is_weekend,
    "is_peak_hour": is_peak_hour,
    "delay_per_meter": delay_per_meter,
    "congestion_intensity": congestion_intensity,
    "city_lat": 0,
    "city_lon": 0,
    "temp": temp,
    "dwpt": dwpt,
    "rhum": rhum,
    "prcp": prcp,
    "wspd": wspd,
    "pres": pres,
    "is_raining": is_raining
}

# match feature order
input_df = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Congestion"):

    pred = model.predict(input_df)[0]
    level = int(pred) + 1 if pred < 5 else 5

    icon, label, desc = LEVEL_INFO[pred]

    st.subheader("📊 Result")
    st.success(f"{icon} {label}")
    st.write(desc)

    st.write("### Weather Used")
    st.write(f"{weather_option}")
    st.write(f"Temp: {temp}°C | Rain: {prcp} mm | Humidity: {rhum}%")

    st.write("### Feature Summary")
    st.dataframe(input_df.T)
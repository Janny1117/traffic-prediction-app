# =============================================================================
# Traffic Congestion Prediction - Streamlit Web App (Final Version)
# Model     : XGBoost (xgboost.pkl)
# Features  : 25 (18 mobility + 7 weather from Meteostat/Open-Meteo)
# Weather   : Open-Meteo API — live, free, no API key needed
#             weather features ARE real model inputs (not display only)
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import requests
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Malaysia Traffic Congestion Predictor",
    page_icon="🚦",
    layout="centered",
)

# ── Load model artifacts ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    model    = joblib.load(os.path.join(BASE_DIR, "model", "xgboost.pkl"))
    features = joblib.load(os.path.join(BASE_DIR, "model", "feature_list.pkl"))
    return model, features

model, FEATURES = load_artifacts()

# ── Constants ─────────────────────────────────────────────────────────────────
LEVEL_INFO = {
    1: ("🟢", "Level 1 — Free Flow",           "#2ecc71", "Traffic is moving smoothly. No congestion detected."),
    2: ("🔵", "Level 2 — Light Congestion",     "#3498db", "Minor slowdowns. Generally passable."),
    3: ("🟡", "Level 3 — Moderate Congestion",  "#f39c12", "Noticeable delays. Allow extra travel time."),
    4: ("🟠", "Level 4 — Heavy Congestion",     "#e67e22", "Significant delays. Consider alternate routes."),
    5: ("🔴", "Level 5 — Severe / Standstill",  "#e74c3c", "Severe gridlock. Road is nearly at a stop."),
}

ROAD_TYPE_MAP = {
    "Street":           1,
    "Primary Street":   2,
    "Ramp":             4,
    "Major Highway":    6,
    "Secondary Street": 7,
    "Private Road":     17,
}

# Cities with coordinates for live weather fetch
CITY_MAP = {
    "Melaka":        {"encoded": 0, "lat": 2.1896,  "lon": 102.2501},
    "Ayer Keroh":    {"encoded": 1, "lat": 2.2694,  "lon": 102.2808},
    "Tanjong Kling": {"encoded": 2, "lat": 2.2280,  "lon": 102.1442},
    "Sungai Udang":  {"encoded": 3, "lat": 2.2453,  "lon": 102.1868},
}

# Median fallback values (Malaysia climate averages)
WEATHER_FALLBACK = {
    "temp": 28.0, "dwpt": 24.0, "rhum": 80.0,
    "prcp": 0.0,  "wspd": 10.0, "pres": 1010.0,
    "is_raining": 0,
}

# Median fallback for non-user mobility features
MOBILITY_MEDIANS = {
    "length_m":          487.0,
    "alert_count":       11.0,
    "confidence":        0.8,
    "reliability":       6.5,
    "drivers_count":     0.0,
    "congestion_intensity": 73050.0,  # median delay * length
}

# ── Live Weather from Open-Meteo ──────────────────────────────────────────────
@st.cache_data(ttl=1800)
def fetch_weather(lat, lon):
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,precipitation,"
            f"weather_code,wind_speed_10m,surface_pressure,dew_point_2m"
            f"&timezone=Asia%2FKuala_Lumpur"
        )
        resp = requests.get(url, timeout=6)
        c    = resp.json().get("current", {})
        prcp = float(c.get("precipitation") or 0)

        def wmo_label(code):
            if code == 0:              return "☀️ Clear Sky"
            elif code in [1, 2]:       return "🌤️ Partly Cloudy"
            elif code == 3:            return "☁️ Overcast"
            elif code in [45, 48]:     return "🌫️ Foggy"
            elif code in [51,53,55]:   return "🌦️ Drizzle"
            elif code in [61, 63]:     return "🌧️ Light Rain"
            elif code == 65:           return "🌧️ Heavy Rain"
            elif code in [80,81,82]:   return "🌦️ Rain Showers"
            elif code in [95,96,99]:   return "⛈️ Thunderstorm"
            else:                      return "🌡️ Unknown"

        return {
            "success":     True,
            "temp":        float(c.get("temperature_2m")       or 28.0),
            "dwpt":        float(c.get("dew_point_2m")         or 24.0),
            "rhum":        float(c.get("relative_humidity_2m") or 80.0),
            "prcp":        prcp,
            "wspd":        float(c.get("wind_speed_10m")       or 10.0),
            "pres":        float(c.get("surface_pressure")     or 1010.0),
            "is_raining":  1 if prcp > 0 else 0,
            "description": wmo_label(c.get("weather_code", 0)),
        }
    except Exception as e:
        return {**WEATHER_FALLBACK,
                "success": False,
                "description": "☀️ Clear (fallback — API unavailable)",
                "error": str(e)}

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🚦 Malaysia Urban Traffic Congestion Predictor")
st.markdown(
    "Predicts urban traffic congestion **(1 = Free Flow → 5 = Standstill)** "
    "using Waze mobility data and live Meteostat weather."
)
st.divider()

# ── Inputs ────────────────────────────────────────────────────────────────────
st.subheader("📥 Enter Traffic Conditions")

# Location
st.markdown("**📍 Location**")
city_name  = st.selectbox("🏙️ City", list(CITY_MAP.keys()))
city_info  = CITY_MAP[city_name]
city_enc   = city_info["encoded"]
city_lat   = city_info["lat"]
city_lon   = city_info["lon"]

# Fetch live weather immediately
weather = fetch_weather(city_lat, city_lon)

# ── Weather panel ─────────────────────────────────────────────────────────────
st.markdown("**🌤️ Live Weather (Meteostat via Open-Meteo API)**")
if weather["success"]:
    wc1, wc2, wc3, wc4 = st.columns(4)
    wc1.metric("🌡️ Temp",     f"{weather['temp']}°C")
    wc2.metric("💧 Humidity", f"{weather['rhum']}%")
    wc3.metric("🌂 Rainfall", f"{weather['prcp']} mm")
    wc4.metric("💨 Wind",     f"{weather['wspd']} km/h")
    st.success(
        f"**{weather['description']}** · "
        f"Dew Point: {weather['dwpt']}°C · "
        f"Pressure: {weather['pres']} hPa\n\n"
        f"✅ These 7 weather values are fed directly into the model as features."
    )
    if weather["prcp"] > 5:
        st.warning("🌧️ Significant rainfall — model will factor this into the prediction.")
    elif weather["is_raining"]:
        st.info("🌦️ Light rain detected — minor congestion impact expected.")
else:
    st.warning(
        f"⚠️ Live weather unavailable — using Malaysia climate averages as fallback. "
        f"Prediction still works normally."
    )

st.divider()

# Road conditions
st.markdown("**🚘 Road Conditions**")
col1, col2 = st.columns(2)
with col1:
    road_type_lbl = st.selectbox("🛣️ Road Type", list(ROAD_TYPE_MAP.keys()))
    speed_kmh     = st.slider("🚗 Current Speed (km/h)", 0.0, 120.0, 10.0, step=0.5)
with col2:
    hour      = st.slider("🕐 Hour of Day", 0, 23, 8)
    delay_sec = st.slider("⏱️ Delay (seconds)", 0, 7200, 150, step=10)

st.divider()

# Demo scenarios
with st.expander("💡 Demo Scenarios — settings to trigger each level"):
    st.markdown("""
| Level | Speed (km/h) | Delay (sec) | Road Type | Hour |
|-------|-------------|-------------|-----------|------|
| 🟢 1 — Free Flow | 65 | 0 | Major Highway | 3 |
| 🔵 2 — Light | 42 | 60 | Primary Street | 10 |
| 🟡 3 — Moderate | 22 | 300 | Primary Street | 8 |
| 🟠 4 — Heavy | 8 | 900 | Street | 17 |
| 🔴 5 — Standstill | 1 | 3000 | Street | 18 |
""")

# ── Build feature vector (25 features matching feature_list.pkl) ──────────────
road_type_val        = ROAD_TYPE_MAP[road_type_lbl]
length_m             = MOBILITY_MEDIANS["length_m"]
alert_count          = MOBILITY_MEDIANS["alert_count"]
confidence           = MOBILITY_MEDIANS["confidence"]
reliability          = MOBILITY_MEDIANS["reliability"]
drivers_count        = MOBILITY_MEDIANS["drivers_count"]
regular_speed_kmh    = max(speed_kmh * 2.5, speed_kmh + 10)
day_of_week          = datetime.now().weekday()
is_weekend           = 1 if day_of_week >= 5 else 0
is_peak_hour         = 1 if hour in list(range(7,10)) + list(range(17,20)) else 0
delay_per_meter      = delay_sec / (length_m + 1)
congestion_intensity = delay_sec * length_m

# All 25 features in exact order from feature_list.pkl
# ['city','road_type','speed_kmh','delay_sec','length_m','alert_count',
#  'confidence','reliability','drivers_count','regular_speed_kmh','hour',
#  'day_of_week','is_weekend','is_peak_hour','delay_per_meter',
#  'congestion_intensity','city_lat','city_lon',
#  'temp','dwpt','rhum','prcp','wspd','pres','is_raining']

feature_values = {
    # Mobility features
    "city":                 city_enc,
    "road_type":            road_type_val,
    "speed_kmh":            speed_kmh,
    "delay_sec":            delay_sec,
    "length_m":             length_m,
    "alert_count":          alert_count,
    "confidence":           confidence,
    "reliability":          reliability,
    "drivers_count":        drivers_count,
    "regular_speed_kmh":    regular_speed_kmh,
    # Time features
    "hour":                 hour,
    "day_of_week":          day_of_week,
    "is_weekend":           is_weekend,
    "is_peak_hour":         is_peak_hour,
    # Derived features
    "delay_per_meter":      delay_per_meter,
    "congestion_intensity": congestion_intensity,
    # Location features
    "city_lat":             city_lat,
    "city_lon":             city_lon,
    # Weather features (7 — real model inputs from Meteostat/Open-Meteo)
    "temp":                 weather["temp"],
    "dwpt":                 weather["dwpt"],
    "rhum":                 weather["rhum"],
    "prcp":                 weather["prcp"],
    "wspd":                 weather["wspd"],
    "pres":                 weather["pres"],
    "is_raining":           weather["is_raining"],
}

# Build dataframe in EXACT column order from feature_list.pkl
input_df = pd.DataFrame(
    [[feature_values.get(f, 0) for f in FEATURES]],
    columns=FEATURES
)

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("🔍 Predict Congestion Level", type="primary", use_container_width=True):

    raw_pred = model.predict(input_df)[0]
    # XGBoost trained on 0-indexed (0-4), add 1 to get level 1-5
    level = max(1, min(5, int(raw_pred) + 1))

    icon, label, color, description = LEVEL_INFO[level]

    st.markdown("---")
    st.subheader("📊 Prediction Result")

    st.markdown(
        f"""
        <div style="background:{color}22;border-left:6px solid {color};
                    padding:24px;border-radius:12px;text-align:center;margin-bottom:16px;">
            <div style="font-size:48px;">{icon}</div>
            <h2 style="color:{color};margin:8px 0 4px;">{label}</h2>
            <p style="color:#555;margin:0;font-size:14px;">
                {city_name} · {speed_kmh} km/h · {delay_sec}s delay ·
                {road_type_lbl} · {hour:02d}:00 · {weather['description']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"<p style='font-size:15px;'>{description}</p>", unsafe_allow_html=True)

    # Confidence bar chart
    try:
        proba = model.predict_proba(input_df)[0]
        if len(proba) < 5:
            padded = np.zeros(5)
            for i, p in enumerate(proba): padded[i] = p
            proba = padded
        proba_df = pd.DataFrame({
            "Congestion Level": [
                f"{LEVEL_INFO[i+1][0]} Level {i+1} — "
                f"{LEVEL_INFO[i+1][1].split('—')[1].strip()}"
                for i in range(5)
            ],
            "Probability (%)": (proba * 100).round(1),
        })
        st.markdown("**Model Confidence by Level**")
        st.bar_chart(proba_df.set_index("Congestion Level"), height=220)
    except Exception:
        pass

    if is_peak_hour:
        st.warning("⚠️ Peak hour (7–9am or 5–7pm) — congestion is typically higher.")
    if weather["is_raining"]:
        st.warning(f"🌧️ Rainfall ({weather['prcp']} mm) has been factored into this prediction.")

    # Full inputs summary
    with st.expander("🔎 View All 25 Inputs Used for Prediction"):
        summary = pd.DataFrame({
            "Feature": FEATURES,
            "Value": [feature_values.get(f, 0) for f in FEATURES],
        })
        st.dataframe(summary, hide_index=True, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model",       "XGBoost")
c2.metric("Features",    "25 (incl. weather)")
c3.metric("Weather",     "Open-Meteo API")
c4.metric("Mobility",    "Waze API")
st.caption(
    "Weather (temp, dew point, humidity, rainfall, wind, pressure, is_raining) is fetched "
    "live from Open-Meteo and used as real model input features — matching the Meteostat "
    "weather variables the XGBoost model was trained on."
)
st.caption("Phase 6 Deployment | Predicting Urban Traffic Congestion in Malaysia | CRISP-DM")
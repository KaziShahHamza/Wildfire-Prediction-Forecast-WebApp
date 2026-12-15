"""wildfile.app"""
import streamlit as st
import pandas as pd
import os
import plotly.express as px

from services.weather import fetch_weather_forecast
from services.modis import fetch_modis
from services.fire import fetch_fire_last_7
from services.features import update_history
from services.model import predict_fire

def fmt_pct(x, decimals=1):
    return round(float(x) * 100, decimals)


st.set_page_config(page_title="California Wildfire Forecast", layout="wide")
st.title("California Wildfire 3-Day Forecast")

# -------------------------
# Disclaimer
# -------------------------
st.markdown(
    """
    <p style="font-size:14px;">
    Wildfire probability is estimated using:
    <ul>
        <li>3-day weather forecasts (temperature, precipitation, wind)</li>
        <li>MODIS satellite features (NDVI, EVI, LST)</li>
        <li>Fire activity in the past 7 days around the city</li>
    </ul>
    <strong>Probability</strong> indicates the model's estimate of wildfire occurrence (0–100%).<br>
    <strong>Confidence</strong> shows prediction extremity: higher near very low (<25%) or very high (>75%) probabilities.<br>
    <strong>Risk Bands:</strong> Low (<25%), Moderate (25–50%), High (>50%)<br>
    These predictions are <strong>approximations</strong> and should not be used as guarantees.
    </p>
    """,
    unsafe_allow_html=True
)

with st.expander("How Probability and Confidence Are Calculated", expanded=False):
    st.markdown(
        """
        <p style="font-size:14px;">
        The wildfire forecast is computed using a combination of weather, satellite, and fire history features:
        <ul>
            <li>3-day weather forecasts (temperature, precipitation, wind)</li>
            <li>MODIS satellite features (NDVI, EVI, LST)</li>
            <li>Fire activity in the past 7 days around the city</li>
        </ul>
        </p>

        <p style="font-size:14px;">
        <strong>Probability (PROB)</strong>: The model outputs a value between 0 and 1 representing the likelihood of a wildfire.<br>
        <em>PROB_PERCENT = PROB × 100</em> → e.g., PROB = 0.25 → 25% chance of wildfire.
        </p>

        <p style="font-size:14px;">
        <strong>Confidence (CONFIDENCE)</strong>: Measures how extreme the prediction is, computed as:<br>
        <em>CONFIDENCE = 1 - |0.5 - PROB| × 2</em><br>
        <em>CONF_PERCENT = CONFIDENCE × 100</em><br>
        Higher confidence near very low (<25%) or very high (>75%) probabilities, lower near 50%.
        </p>

        <p style="font-size:14px;">
        <strong>Interpretation:</strong><br>
        <ul>
            <li>Probability 0–25% → Low chance of wildfire</li>
            <li>Probability 25–50% → Moderate chance</li>
            <li>Probability >50% → High chance</li>
            <li>Confidence 0–50% → Model is uncertain</li>
            <li>Confidence 50–100% → Model is more sure about the prediction</li>
        </ul>
        </p>

        <p style="font-size:14px;">
        These predictions are <strong>approximations</strong> and should not be used as guarantees.
        </p>
        """,
        unsafe_allow_html=True
    )


# -------------------------
# Cities to predict
# -------------------------
CITIES = {
    "Los Angeles": (34.05, -118.25),
    "San Francisco": (37.77, -122.42)
}



# Create a container for side-by-side city forecasts
city_cols = st.columns(len(CITIES))

for idx, (city, (LAT, LON)) in enumerate(CITIES.items()):
    with city_cols[idx]:
        st.header(city)

        # -------------------------
        # Static environmental data
        # -------------------------
        modis = fetch_modis(LAT, LON)
        fire_last_7 = fetch_fire_last_7(LAT, LON, city_name=city)

        # -------------------------
        # 3-day weather forecast
        # -------------------------
        forecast = fetch_weather_forecast(LAT, LON, days=3)
        predictions = []

        for day in forecast:
            row = {**day, **modis, "fire_last_7": fire_last_7}
            df_temp = update_history(row, city=city)
            latest = df_temp.iloc[-1]

            prob = float(predict_fire(latest.to_dict()))
            confidence = abs(prob - 0.5) * 2
            confidence = max(0.0, min(1.0, confidence))



            predictions.append({
                "DATE": latest["DATE"],
                "PROB": prob,
                "CONFIDENCE": confidence
            })

        forecast_df = pd.DataFrame(predictions)
        forecast_df["PROB_PERCENT"] = forecast_df["PROB"].apply(lambda x: fmt_pct(x, 1))
        forecast_df["CONF_PERCENT"] = forecast_df["CONFIDENCE"].apply(lambda x: fmt_pct(x, 0))


        # ------------------------- 
        # Display colored cards for probability/confidence
        # -------------------------
        for idx2, row in forecast_df.iterrows():
            prob = row["PROB"]
            conf = row["CONFIDENCE"]
            prob_pct = row["PROB_PERCENT"]
            conf_pct = row["CONF_PERCENT"]

            # Color-coded risk card
            if prob < 0.25:
                risk_color = "#16af16"  # Green
                risk_text = "Low"
            elif prob < 0.5:
                risk_color = "#f7b017"  # Yellow/Orange
                risk_text = "Moderate"
            else:
                risk_color = "#f11818"  # Red
                risk_text = "High"

            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, {risk_color}33, {risk_color}99); /* soft gradient */
                    padding: 20px;
                    border-radius: 15px;
                    text-align: center;
                    margin-bottom: 15px;
                    box-shadow: 0 4px 12px rgba(0,0,0,0.15); /* subtle shadow */
                    transition: transform 0.2s;
                ">
                    <h3 style="margin-bottom:5px; font-size:26px;">{row['DATE']}</h3>
                    <p style="font-size:24px; margin:2px 0; font-weight:bold;"> Probability: {prob_pct}%</p>
                    <span style="margin:2px 0; font-size:16px; padding:2px 8px;border-radius:12px;border: 1.5px solid #555;"> Confidence: {conf_pct}%</span>
                    <p style="margin-top:8px; font-size:18px; font-weight:600;"> Risk Level: {risk_text}</p>
                </div>

                """,
                unsafe_allow_html=True
            )

        # -------------------------
        # 3-day Probability Trend Chart
        # -------------------------
        fig = px.line(
            forecast_df, x="DATE", y="PROB_PERCENT",
            title=f"{city} 3-Day Wildfire Probability Trend",
            markers=True,
            labels={"PROB_PERCENT": "Probability (%)", "DATE": "Date"}
        )
        st.plotly_chart(fig, use_container_width=True)

        # -------------------------
        # Raw Features (always expanded)
        # -------------------------
        st.subheader(f"{city} Latest Environmental Features")

        # Convert the dict to a dataframe for a clean tabular display
        latest_df = pd.DataFrame(list(latest.to_dict().items()), columns=["Feature", "Value"])
        latest_df["Value"] = latest_df["Value"].apply(lambda x: round(x, 2) if isinstance(x, (int, float)) else x)
        # st.table(latest_df)

        # -------------------------
        # Latest Environmental Features (Enhanced Academic Style)
        # -------------------------
        st.subheader(f"{city} Latest Environmental Features")

        latest_df = pd.DataFrame(
            list(latest.to_dict().items()),
            columns=["Feature", "Value"]
        )

        # Format metrics to exactly 2 decimal points
        latest_df["Value"] = latest_df["Value"].apply(
            lambda x: f"{x:.2f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else x
        )

        # Sort alphabetically
        latest_df = latest_df.sort_values("Feature")

        styled_latest = (
            latest_df.style
            .hide(axis="index")
            # Body cell styling
            .set_properties(**{
                "font-size": "20px",
                "text-align": "left",
                "padding": "8px"
            })
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("font-size", "24px"),       # Large header
                        ("font-weight", "bold"),     # Bold header
                        ("text-align", "center"),
                        ("background-color", "#f0f2f6"),
                        ("color", "#3F3131"),
                        ("border-bottom", "1px solid #31333F"),
                        ("padding", "8px")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("border-bottom", "1px solid #e6e9ef")
                    ]
                }
            ])
        )

        # Using st.write(styled_latest) or st.table() 
        # Note: st.table renders static HTML which honors these CSS styles best
        st.table(styled_latest)

    # -------------------------
    # Historical Rolling Features (Synced Academic Style)
    # -------------------------
    st.subheader(f"{city} Historical Rolling Features")

    csv_file = f"data_store/history_{city.replace(' ', '_')}.csv"

    if os.path.exists(csv_file):
        df_hist = pd.read_csv(csv_file)

        # Select only relevant rolling features for clarity
        selected_columns = [
            "DATE", "PRECIPITATION", "MAX_TEMP", "MIN_TEMP", 
            "AVG_WIND_SPEED", "TEMP_RANGE", "dryness", 
            "roll_precip_7", "roll_wind_7", "roll_temp_range_7"
        ]

        # Keep only existing columns
        selected_columns = [col for col in selected_columns if col in df_hist.columns]
        df_hist = df_hist[selected_columns]

        # --- FORMATTING STEP ---
        # Apply exactly 2 decimal points to all numeric columns
        for col in df_hist.select_dtypes(include=["float", "int"]).columns:
            df_hist[col] = df_hist[col].apply(lambda x: f"{x:.2f}")

        styled_hist = (
            df_hist.style
            .hide(axis="index")
            # Body cell styling (match design language)
            .set_properties(**{
                "font-size": "20px",        # same visual weight as top table
                "text-align": "left",
                "padding": "8px"
            })
            .set_table_styles([
                {
                    "selector": "th",
                    "props": [
                        ("font-size", "24px"),        # Same large header
                        ("font-weight", "bold"),      # Bold header
                        ("text-align", "center"),     # Centered header
                        ("background-color", "#f0f2f6"),
                        ("color", "#3F3131"),
                        ("border-bottom", "1px solid #31333F"),
                        ("padding", "8px")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("border-bottom", "1px solid #e6e9ef")
                    ]
                },
                {
                    "selector": "table",
                    "props": [
                        ("border-collapse", "collapse"),
                        ("width", "100%")
                    ]
                }
            ])
        )

        st.table(styled_hist)
    else:
        st.info("No historical data available yet for this city.")



"""California Wildfire 3-Day Forecast — Streamlit dashboard entrypoint."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.explain import build_shap_bar_option, explain_prediction
from services.features import build_feature_timeseries
from services.fire import fetch_fire_activity
from services.locations import (
    CA_LAT_BOUNDS,
    CA_LON_BOUNDS,
    CALIFORNIA_WUI_PRESETS,
    DEFAULT_PRESET_NAMES,
    Location,
    build_risk_map_deck,
    classify_risk,
)
from services.model import predict_fire_series
from services.modis import fetch_modis
from services.weather import fetch_weather_forecast


def fmt_pct(x: float, decimals: int = 1) -> float:
    """Convert a 0–1 probability or margin to a rounded percentage."""
    return round(float(x) * 100.0, decimals)


def decision_margin(prob: float) -> float:
    """Compute prediction extremity / decision margin: |prob - 0.5| * 2 in [0, 1]."""
    return max(0.0, min(1.0, abs(float(prob) - 0.5) * 2.0))


st.set_page_config(
    page_title="California wildfire 3-day forecast",
    page_icon=":material/local_fire_department:",
    layout="wide",
)

if "custom_location" not in st.session_state:
    st.session_state.custom_location = None

st.title("California wildfire 3-day forecast", anchor=False)
st.caption(
    "Wildland-urban interface (WUI) risk estimates combining Open-Meteo 10-day weather, "
    "MODIS satellite vegetation & land surface temperature, and 7-day FIRMS active fires."
)

with st.expander("How probability, decision margin, and SHAP work", icon=":material/help:"):
    st.markdown(
        """
This dashboard scores an 18-feature **XGBoost** classifier across a 10-day daily timeline
(7 historical days + 3 forecast days) for each selected California location:

- **Probability (`PROB`)**: Model-estimated likelihood of wildfire occurrence (`0–100%`).
- **Decision margin**: `|PROB − 0.5| × 2 × 100%` — measures how far the prediction lies from the
  50% decision boundary (higher near very low or very high probabilities, lower near 50%).
- **Risk bands**: **Low** (`< 25%`), **Moderate** (`25–50%`), **High** (`≥ 50%`).
- **SHAP drivers**: Exact `TreeExplainer` log-odds attributions showing which weather,
  vegetation, and recent-fire features push risk up or down for the peak forecast day.

*Predictions are statistical approximations for research and situational awareness, not official fire alerts.*
        """
    )

# -------------------------
# Location selector & custom coordinate form
# -------------------------
with st.container(border=True):
    st.markdown("**Monitoring regions**")
    selected_names = st.pills(
        "California WUI presets",
        options=list(CALIFORNIA_WUI_PRESETS.keys()),
        default=DEFAULT_PRESET_NAMES,
        selection_mode="multi",
        key="wui_presets",
    )

    with st.expander("Add custom California coordinates", icon=":material/add_location_alt:"):
        with st.form("custom_location_form", border=False):
            c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1], vertical_alignment="bottom")
            custom_name = c1.text_input(
                "Location label",
                value="Custom CA point",
                max_chars=48,
                key="custom_name_input",
            )
            custom_lat = c2.number_input(
                "Latitude (°N)",
                min_value=CA_LAT_BOUNDS[0],
                max_value=CA_LAT_BOUNDS[1],
                value=36.75,
                step=0.05,
                format="%.4f",
                key="custom_lat_input",
            )
            custom_lon = c3.number_input(
                "Longitude (°E)",
                min_value=CA_LON_BOUNDS[0],
                max_value=CA_LON_BOUNDS[1],
                value=-119.77,
                step=0.05,
                format="%.4f",
                key="custom_lon_input",
            )
            submitted = c4.form_submit_button("Add point", width="stretch")

        if submitted:
            label = custom_name.strip() or f"Custom ({custom_lat:.2f}, {custom_lon:.2f})"
            st.session_state.custom_location = Location(
                name=label,
                lat=float(custom_lat),
                lon=float(custom_lon),
                region="Custom",
                description=f"User-defined coordinates ({custom_lat:.4f}, {custom_lon:.4f}).",
            )

        if st.session_state.custom_location is not None:
            col_info, col_clear = st.columns([4, 1], vertical_alignment="center")
            loc = st.session_state.custom_location
            col_info.caption(f"Active custom point: **{loc.name}** ({loc.lat:.4f}, {loc.lon:.4f})")
            if col_clear.button("Remove custom point", key="clear_custom_loc", width="stretch"):
                st.session_state.custom_location = None
                st.rerun()

active_locations: list[Location] = [
    CALIFORNIA_WUI_PRESETS[name] for name in (selected_names or [])
]
if st.session_state.custom_location is not None:
    active_locations.append(st.session_state.custom_location)

if not active_locations:
    st.info(
        "Select at least one California WUI preset above or add a custom coordinate point.",
        icon=":material/info:",
    )
    st.stop()

# -------------------------
# Fetch & score all selected locations
# -------------------------
location_results: list[dict] = []
map_rows: list[dict] = []

with st.spinner("Fetching weather, MODIS satellite indices, and FIRMS active fires..."):
    for loc in active_locations:
        weather_days = fetch_weather_forecast(loc.lat, loc.lon, days=3, past_days=7)
        modis = fetch_modis(loc.lat, loc.lon)
        fire_info = fetch_fire_activity(loc.lat, loc.lon)
        fire_count = int(fire_info["count"])

        ts_df = build_feature_timeseries(weather_days, modis=modis, fire_last_7=fire_count)
        ts_df["PROB"] = predict_fire_series(ts_df)
        ts_df["PROB_PERCENT"] = ts_df["PROB"].apply(lambda x: fmt_pct(x, 1))
        ts_df["MARGIN"] = ts_df["PROB"].apply(decision_margin)
        ts_df["MARGIN_PERCENT"] = ts_df["MARGIN"].apply(lambda x: fmt_pct(x, 1))

        forecast_df = ts_df[ts_df["PERIOD"] == "Forecast"].reset_index(drop=True)
        peak_idx = int(forecast_df["PROB"].idxmax()) if not forecast_df.empty else 0
        peak_row = forecast_df.iloc[peak_idx] if not forecast_df.empty else ts_df.iloc[-1]
        peak_prob = float(peak_row["PROB"])
        risk = classify_risk(peak_prob)
        shap_info = explain_prediction(peak_row.to_dict(), top_n=8)

        location_results.append(
            {
                "location": loc,
                "ts_df": ts_df,
                "forecast_df": forecast_df,
                "modis": modis,
                "fire_info": fire_info,
                "peak_prob": peak_prob,
                "peak_date": str(peak_row["DATE"]),
                "risk": risk,
                "shap_info": shap_info,
            }
        )
        map_rows.append(
            {
                "name": loc.name,
                "lat": loc.lat,
                "lon": loc.lon,
                "prob_pct": fmt_pct(peak_prob, 1),
                "risk_level": risk["level"],
                "color": risk["rgba"],
                "radius": int(14000 + peak_prob * 26000),
                "fire_last_7": fire_count,
                "ndvi": round(float(peak_row["NDVI"]), 2),
                "lst_c": round(float(peak_row["LST_C"]), 1),
            }
        )

# -------------------------
# Top KPI summary strip
# -------------------------
highest_result = max(location_results, key=lambda r: r["peak_prob"])
total_fires = sum(int(r["fire_info"]["count"]) for r in location_results)
with st.container(horizontal=True):
    st.metric(
        "Monitored regions",
        f"{len(location_results)}",
        "California WUI points",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Highest 3-day peak risk",
        f"{fmt_pct(highest_result['peak_prob'], 1):.1f}%",
        f"{highest_result['risk']['level']} · {highest_result['location'].name}",
        delta_color="off",
        border=True,
    )
    st.metric(
        "7-day active fire detections",
        f"{total_fires}",
        "Within ~25 km of selected regions",
        delta_color="off",
        border=True,
    )

# -------------------------
# California overview risk map
# -------------------------
with st.container(border=True):
    st.subheader("California wildfire risk overview", anchor=False)
    map_df = pd.DataFrame(map_rows)
    st.pydeck_chart(
        build_risk_map_deck(map_df),
        height=340,
        alt="Interactive map of selected California WUI monitoring locations colored by peak 3-day wildfire risk",
    )

# -------------------------
# Per-region forecast cards, 10-day timeline & SHAP drivers
# -------------------------
cols = st.columns(min(len(location_results), 2))

for idx, result in enumerate(location_results):
    loc = result["location"]
    ts_df = result["ts_df"]
    forecast_df = result["forecast_df"]
    fire_info = result["fire_info"]
    risk = result["risk"]

    with cols[idx % len(cols)]:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader(loc.name, anchor=False)
                st.badge(
                    f"{risk['level']} risk",
                    color=risk["badge_color"],
                )
            st.caption(
                f"{loc.region} ({loc.lat:.2f}°N, {loc.lon:.2f}°E) · "
                f"7-day active fires: {fire_info['count']} ({fire_info['source']})"
            )

            # 3-day forecast metrics
            day_cols = st.columns(len(forecast_df))
            for d_idx, (_, frow) in enumerate(forecast_df.iterrows()):
                day_risk = classify_risk(float(frow["PROB"]))
                with day_cols[d_idx]:
                    st.metric(
                        label=str(frow["DATE"]),
                        value=f"{frow['PROB_PERCENT']:.1f}%",
                        delta=f"{day_risk['level']} · Margin {frow['MARGIN_PERCENT']:.1f}%",
                        delta_color="off",
                        border=True,
                    )

            # 10-day probability trend chart (ECharts: 7 historical + 3 forecast)
            chart_df = ts_df[["DATE", "PERIOD", "PROB_PERCENT"]].copy()
            forecast_start_date = (
                str(forecast_df.iloc[0]["DATE"])
                if not forecast_df.empty
                else str(chart_df.iloc[-1]["DATE"])
            )
            forecast_end_date = str(chart_df.iloc[-1]["DATE"])

            st.markdown("**10-day wildfire probability trend (7d history + 3d forecast)**")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": "4%", "right": "4%", "top": 28, "bottom": 28, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 100, "name": "Prob (%)"},
                    "series": [
                        {
                            "type": "line",
                            "name": "Wildfire probability (%)",
                            "smooth": False,
                            "encode": {"x": "DATE", "y": "PROB_PERCENT"},
                            "markLine": {
                                "silent": True,
                                "symbol": "none",
                                "data": [
                                    {"yAxis": 25, "name": "Moderate (25%)"},
                                    {"yAxis": 50, "name": "High (50%)"},
                                ],
                            },
                            "markArea": {
                                "data": [
                                    [
                                        {"name": "3-day forecast", "xAxis": forecast_start_date},
                                        {"xAxis": forecast_end_date},
                                    ]
                                ],
                                "label": {"position": "top"},
                            },
                        }
                    ],
                },
                height=250,
                key=f"trend_{idx}_{loc.name}",
                alt=(
                    f"10-day wildfire probability trend for {loc.name} from "
                    f"{chart_df.iloc[0]['DATE']} to {forecast_end_date} with 3-day forecast window highlighted"
                ),
            )

            # Per-region SHAP feature driver breakdown
            shap_info = result["shap_info"]
            top_drivers = shap_info["top_drivers"]
            shap_option, _ = build_shap_bar_option(top_drivers)
            st.markdown(f"**Top risk drivers ({result['peak_date']})**")
            st.echarts_chart(
                shap_option,
                height=60 + 28 * len(top_drivers),
                key=f"shap_{idx}_{loc.name}",
                alt=(
                    f"Top {len(top_drivers)} SHAP feature drivers for {loc.name} on "
                    f"{result['peak_date']} showing factors increasing or reducing wildfire risk"
                ),
            )

            # Compact 10-day feature summary table
            display_cols = [
                "DATE",
                "PERIOD",
                "PROB_PERCENT",
                "MAX_TEMP",
                "MIN_TEMP",
                "PRECIPITATION",
                "AVG_WIND_SPEED",
                "LST_C",
                "NDVI",
                "roll_precip_7",
                "roll_wind_7",
            ]
            with st.expander("10-day environmental features", icon=":material/table_chart:"):
                st.dataframe(
                    ts_df[display_cols],
                    hide_index=True,
                    column_config={
                        "DATE": st.column_config.TextColumn("Date"),
                        "PERIOD": st.column_config.TextColumn("Period"),
                        "PROB_PERCENT": st.column_config.NumberColumn("Prob (%)", format="%.1f%%"),
                        "MAX_TEMP": st.column_config.NumberColumn("Max (°F)", format="%.1f"),
                        "MIN_TEMP": st.column_config.NumberColumn("Min (°F)", format="%.1f"),
                        "PRECIPITATION": st.column_config.NumberColumn("Precip (in)", format="%.2f"),
                        "AVG_WIND_SPEED": st.column_config.NumberColumn("Wind (mph)", format="%.1f"),
                        "LST_C": st.column_config.NumberColumn("LST (°C)", format="%.1f"),
                        "NDVI": st.column_config.NumberColumn("NDVI", format="%.3f"),
                        "roll_precip_7": st.column_config.NumberColumn("7d precip (in)", format="%.2f"),
                        "roll_wind_7": st.column_config.NumberColumn("7d wind (mph)", format="%.1f"),
                    },
                    alt=f"10-day historical and forecast weather and MODIS features for {loc.name}",
                )

"""
California Wildfire Forecast — KPI summary strip, summary table, and region cards.

Provides formatting helpers (`fmt_pct`, `decision_margin`), the top KPI strip,
a compact 3-day regional risk summary table (`render_summary_table`) for the
overview map page, and full-width bordered region cards (`render_region_card`)
displaying 3-day forecast metrics, side-by-side 10-day ECharts probability
trend and SHAP feature driver charts, and an always-visible 10-day
environmental features table.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from services.explain import build_shap_bar_option

# Compact 11-column subset shown by default in the 10-day environmental table
FEATURE_TABLE_COLS = [
    "DATE", "PERIOD", "PROB_PERCENT", "MAX_TEMP", "MIN_TEMP",
    "PRECIPITATION", "AVG_WIND_SPEED", "LST_C", "NDVI", "roll_precip_7", "roll_wind_7",
]

# Full 18-feature model input view plus date, period, and predicted probability
ALL_MODEL_TABLE_COLS = [
    "DATE", "PERIOD", "PROB_PERCENT", "PRECIPITATION", "MAX_TEMP", "MIN_TEMP",
    "AVG_WIND_SPEED", "DAY_OF_YEAR", "MONTH", "NDVI", "EVI", "LST_C",
    "fire_last_7", "TEMP_RANGE", "SEASON", "dryness",
    "roll_precip_7", "roll_wind_7", "roll_temp_range_7", "roll_ndvi_3", "roll_evi_3",
]

# Shared column_config with hover tooltips for both compact and full 18-feature views
FEATURE_COLUMN_CONFIG = {
    "DATE": st.column_config.TextColumn("Date"),
    "PERIOD": st.column_config.TextColumn("Period"),
    "PROB_PERCENT": st.column_config.NumberColumn("Prob (%)", format="%.1f%%", help="XGBoost wildfire probability."),
    "MAX_TEMP": st.column_config.NumberColumn("Max (°F)", format="%.1f", help="Daily 2 m max air temp (°F)."),
    "MIN_TEMP": st.column_config.NumberColumn("Min (°F)", format="%.1f", help="Daily 2 m min air temp (°F)."),
    "PRECIPITATION": st.column_config.NumberColumn("Precip (in)", format="%.2f", help="Daily precipitation sum (in)."),
    "AVG_WIND_SPEED": st.column_config.NumberColumn("Wind (mph)", format="%.1f", help="Daily 10 m wind speed (mph)."),
    "DAY_OF_YEAR": st.column_config.NumberColumn("Day of yr", format="%d"),
    "MONTH": st.column_config.NumberColumn("Month", format="%d"),
    "NDVI": st.column_config.NumberColumn("NDVI", format="%.3f", help="MODIS 5 km vegetation greenness."),
    "EVI": st.column_config.NumberColumn("EVI", format="%.3f", help="MODIS 5 km enhanced vegetation index."),
    "LST_C": st.column_config.NumberColumn("LST (°C)", format="%.1f", help="MODIS 5 km land surface temp (°C)."),
    "fire_last_7": st.column_config.NumberColumn("7d fires", format="%d", help="FIRMS detections within ~25 km (7d)."),
    "TEMP_RANGE": st.column_config.NumberColumn("Temp rng (°F)", format="%.1f", help="MAX_TEMP − MIN_TEMP (°F)."),
    "SEASON": st.column_config.NumberColumn("Season", format="%d", help="0: Winter, 1: Spring, 2: Summer, 3: Fall."),
    "dryness": st.column_config.NumberColumn("Dryness", format="%.2f", help="(MAX_TEMP − PRECIP) / (PRECIP + 1)."),
    "roll_precip_7": st.column_config.NumberColumn("7d precip (in)", format="%.2f", help="7-day rolling mean precip."),
    "roll_wind_7": st.column_config.NumberColumn("7d wind (mph)", format="%.1f", help="7-day rolling mean wind."),
    "roll_temp_range_7": st.column_config.NumberColumn("7d rng (°F)", format="%.1f", help="7-day rolling temp range."),
    "roll_ndvi_3": st.column_config.NumberColumn("3d NDVI", format="%.3f", help="3-day rolling mean NDVI."),
    "roll_evi_3": st.column_config.NumberColumn("3d EVI", format="%.3f", help="3-day rolling mean EVI."),
}


# Convert a 0–1 probability or margin into a rounded percentage
def fmt_pct(x: float, decimals: int = 1) -> float:
    """Convert a 0–1 probability or margin to a rounded percentage."""
    return round(float(x) * 100.0, decimals)


# Compute prediction extremity / decision margin in [0, 1]
def decision_margin(prob: float) -> float:
    """Compute prediction extremity / decision margin: |prob - 0.5| * 2 in [0, 1]."""
    return max(0.0, min(1.0, abs(float(prob) - 0.5) * 2.0))


# Render top horizontal KPI summary metrics across all monitored regions
def render_kpi_strip(location_results: Sequence[dict[str, Any]]) -> None:
    """Render the top-level KPI summary strip for all active monitoring regions."""
    highest_result = max(location_results, key=lambda r: r["peak_prob"])
    total_fires = sum(int(r["fire_info"]["count"]) for r in location_results)

    with st.container(horizontal=True):
        st.metric(
            "Monitored areas",
            f"{len(location_results)}",
            "California WUI points",
            delta_color="off",
            border=True,
            help="Total active California monitoring areas (selected sidebar presets plus any custom point).",
        )
        st.metric(
            "Highest 3-day peak risk",
            f"{fmt_pct(highest_result['peak_prob'], 1):.1f}%",
            f"{highest_result['risk']['level']} · {highest_result['location'].name}",
            delta_color="off",
            border=True,
            help="Maximum XGBoost wildfire probability predicted across all monitored areas over the next 3 days.",
        )
        st.metric(
            "7-day active fire detections",
            f"{total_fires}",
            "Within ~25 km of selected areas",
            delta_color="off",
            border=True,
            help="Sum of NASA FIRMS thermal fire detections within ~25 km of each monitored area over the past 7 days.",
        )


# Render a compact 3-day regional risk summary table for the overview map page
def render_summary_table(location_results: Sequence[dict[str, Any]]) -> None:
    """Render a sortable 3-day risk summary table across all monitored regions."""
    rows: list[dict[str, Any]] = []
    for result in location_results:
        loc = result["location"]
        forecast_df = result["forecast_df"]
        fire_info = result["fire_info"]
        modis = result["modis"]
        day_probs = [
            float(forecast_df.iloc[i]["PROB_PERCENT"]) if i < len(forecast_df) else None
            for i in range(3)
        ]
        rows.append(
            {
                "Area": loc.name,
                "Region": loc.region,
                "Risk": result["risk"]["level"],
                "Peak 3d (%)": fmt_pct(result["peak_prob"], 1),
                "Day 1 (%)": day_probs[0],
                "Day 2 (%)": day_probs[1],
                "Day 3 (%)": day_probs[2],
                "7d Fires (25 km)": int(fire_info["count"]),
                "LST (°C)": (
                    round(float(modis["LST_C"]), 1)
                    if modis.get("LST_C") is not None
                    else None
                ),
                "NDVI": (
                    round(float(modis["NDVI"]), 3)
                    if modis.get("NDVI") is not None
                    else None
                ),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("Peak 3d (%)", ascending=False)
    st.subheader(
        ":material/table_chart: 3-day regional risk summary",
        anchor=False,
        help="Sortable 3-day wildfire probability, active fire count, and MODIS satellite summary per area.",
    )
    st.dataframe(
        summary_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Area": st.column_config.TextColumn("Area"),
            "Region": st.column_config.TextColumn("Region"),
            "Risk": st.column_config.TextColumn("Risk", help="Low (<25%), Moderate (25–50%), High (≥50%)."),
            "Peak 3d (%)": st.column_config.NumberColumn(
                "Peak 3d (%)", format="%.1f%%", help="Highest predicted wildfire probability across Days 1–3."
            ),
            "Day 1 (%)": st.column_config.NumberColumn("Day 1 (%)", format="%.1f%%"),
            "Day 2 (%)": st.column_config.NumberColumn("Day 2 (%)", format="%.1f%%"),
            "Day 3 (%)": st.column_config.NumberColumn("Day 3 (%)", format="%.1f%%"),
            "7d Fires (25 km)": st.column_config.NumberColumn(
                "7d fires (25 km)", format="%d", help="NASA FIRMS detections within ~25 km over the past 7 days."
            ),
            "LST (°C)": st.column_config.NumberColumn(
                "LST (°C)", format="%.1f", help="MODIS 5 km daytime land surface temperature in Celsius."
            ),
            "NDVI": st.column_config.NumberColumn(
                "NDVI", format="%.3f", help="MODIS 5 km Normalized Difference Vegetation Index (-0.2 to 1.0)."
            ),
        },
        alt="Compact 3-day wildfire probability and MODIS summary table across monitored California areas",
    )


# Render one full-width bordered region card with side-by-side charts and table
def render_region_card(result: dict[str, Any], idx: int) -> None:
    """Render the full-width forecast card for a single California monitoring region."""
    loc = result["location"]
    ts_df = result["ts_df"]
    forecast_df = result["forecast_df"]
    fire_info = result["fire_info"]
    risk = result["risk"]

    with st.container(border=True):
        # Card header with region name and color+text risk badge
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f":material/location_on: {loc.name}", anchor=False)
            st.badge(f"{risk['level']} risk", color=risk["badge_color"])

        # Boxwise live California time + today's weather & satellite snapshot
        ca_now = datetime.now(ZoneInfo("America/Los_Angeles"))
        today_row = forecast_df.iloc[0] if not forecast_df.empty else ts_df.iloc[-1]
        st.caption(f"{loc.region} ({loc.lat:.2f}°N, {loc.lon:.2f}°E) · Source: {fire_info['source']}")
        snap_items = [
            (":material/schedule: Local time", ca_now.strftime("%I:%M %p %Z"), ca_now.strftime("%a, %b %d")),
            (":material/thermostat: Temp", f"{today_row['MAX_TEMP']:.0f}° / {today_row['MIN_TEMP']:.0f}°F", "High / Low"),
            (":material/air: Wind", f"{today_row['AVG_WIND_SPEED']:.1f} mph", "10 m wind"),
            (":material/water_drop: Precip", f"{today_row['PRECIPITATION']:.2f} in", "Daily sum"),
            (":material/wb_sunny: MODIS LST", f"{today_row['LST_C']:.1f}°C", f"NDVI {today_row['NDVI']:.2f}"),
            (":material/local_fire_department: 7d fires", f"{fire_info['count']}", "Within 25 km"),
        ]
        for i, (col, (lbl, val, sub)) in enumerate(zip(st.columns(6, gap="small"), snap_items)):
            with col, st.container(border=True, height="stretch", key=f"wx_box_r{idx}_{i}"):
                st.markdown(f":small[{lbl}]  \n**{val}**  \n:small[{sub}]")

        # 3-day daily probability and model confidence metric row
        day_cols = st.columns(len(forecast_df))
        for d_idx, (_, frow) in enumerate(forecast_df.iterrows()):
            with day_cols[d_idx]:
                st.metric(
                    label=f":material/calendar_today: {frow['DATE']}",
                    value=f"{frow['PROB_PERCENT']:.1f}%",
                    delta=f"{frow['MARGIN_PERCENT']:.1f}% confidence",
                    delta_color="off",
                    border=True,
                    help=(
                        "XGBoost wildfire probability (0–100%). Confidence is the decision margin "
                        "|PROB − 0.5| × 2 × 100%, showing how far this prediction sits from the 50% boundary."
                    ),
                )

        # Side-by-side 2-column charts: 10-day probability trend + SHAP drivers
        chart_df = ts_df[["DATE", "PERIOD", "PROB_PERCENT"]].copy()
        forecast_start_date = (
            str(forecast_df.iloc[0]["DATE"])
            if not forecast_df.empty
            else str(chart_df.iloc[-1]["DATE"])
        )
        forecast_end_date = str(chart_df.iloc[-1]["DATE"])
        top_drivers = result["shap_info"]["top_drivers"]
        shap_option, _ = build_shap_bar_option(top_drivers)
        chart_height = max(280, 60 + 28 * len(top_drivers))

        trend_col, shap_col = st.columns(2, gap="medium")
        with trend_col:
            st.markdown(
                "**:material/show_chart: 10-day wildfire probability trend (7d history + 3d forecast)**",
                help="Daily XGBoost wildfire probability across the past 7 historical days and next 3 forecast days.",
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {
                        "left": "4%",
                        "right": "4%",
                        "top": 28,
                        "bottom": 28,
                        "containLabel": True,
                    },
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
                height=chart_height,
                key=f"trend_{idx}_{loc.name}",
                alt=(
                    f"10-day wildfire probability trend for {loc.name} from "
                    f"{chart_df.iloc[0]['DATE']} to {forecast_end_date} with 3-day forecast window"
                ),
            )

        with shap_col:
            st.markdown(
                f"**:material/bar_chart: Top risk drivers ({result['peak_date']})**",
                help="Exact SHAP TreeExplainer log-odds contributions for the peak forecast day (red increases risk, blue reduces risk).",
            )
            st.echarts_chart(
                shap_option,
                height=chart_height,
                key=f"shap_{idx}_{loc.name}",
                alt=(
                    f"Top {len(top_drivers)} SHAP feature drivers for {loc.name} on "
                    f"{result['peak_date']} showing factors increasing or reducing wildfire risk"
                ),
            )

        # Compact 3-day forecast table by default with toggles for 10 days & all 18 features
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(
                "**:material/table_chart: Environmental features**",
                help="Shows the 3 forecast days by default. Toggle to expand all 10 days or all 18 XGBoost features.",
            )
            row_mode = st.segmented_control(
                "Table rows",
                options=["3d forecast", "All 10 days"],
                default="3d forecast",
                key=f"feat_rows_{idx}_{loc.name}",
                label_visibility="collapsed",
            )
            col_mode = st.segmented_control(
                "Feature columns",
                options=["Key features", "All 18 model features"],
                default="Key features",
                key=f"feat_cols_{idx}_{loc.name}",
                label_visibility="collapsed",
            )
        selected_cols = ALL_MODEL_TABLE_COLS if col_mode == "All 18 model features" else FEATURE_TABLE_COLS
        table_df = ts_df if row_mode == "All 10 days" else ts_df[ts_df["PERIOD"] == "Forecast"]
        st.dataframe(
            table_df[selected_cols],
            hide_index=True,
            width="stretch",
            column_config=FEATURE_COLUMN_CONFIG,
            alt=f"Historical and forecast weather and MODIS features for {loc.name}",
        )

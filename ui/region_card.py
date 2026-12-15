"""
California Wildfire Forecast — KPI summary strip and per-region forecast cards.

Provides formatting helpers (`fmt_pct`, `decision_margin`), the top KPI strip,
and the bordered per-region card displaying 3-day forecast metrics, a 10-day
Apache ECharts probability trend (7 historical + 3 forecast days), top SHAP
feature drivers, and a collapsible 10-day environmental feature table.
"""

from __future__ import annotations

from typing import Any, Sequence

import streamlit as st

from services.explain import build_shap_bar_option
from services.locations import classify_risk

# Columns shown in the collapsible 10-day environmental feature table
FEATURE_TABLE_COLS = [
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


# Render one bordered per-region forecast card with trend, SHAP, and feature table
def render_region_card(result: dict[str, Any], idx: int) -> None:
    """Render the complete forecast card for a single California monitoring region."""
    loc = result["location"]
    ts_df = result["ts_df"]
    forecast_df = result["forecast_df"]
    fire_info = result["fire_info"]
    risk = result["risk"]

    with st.container(border=True):
        # Card header with region name and color+text risk badge
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(loc.name, anchor=False)
            st.badge(f"{risk['level']} risk", color=risk["badge_color"])

        st.caption(
            f"{loc.region} ({loc.lat:.2f}°N, {loc.lon:.2f}°E) · "
            f"7-day active fires: {fire_info['count']} ({fire_info['source']})"
        )

        # 3-day daily probability and decision-margin metric row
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

        # 10-day probability trend (7 historical + 3 forecast days with risk lines)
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
            height=240,
            key=f"trend_{idx}_{loc.name}",
            alt=(
                f"10-day wildfire probability trend for {loc.name} from "
                f"{chart_df.iloc[0]['DATE']} to {forecast_end_date} with 3-day forecast window"
            ),
        )

        # Per-region SHAP log-odds driver bar chart for the peak forecast day
        top_drivers = result["shap_info"]["top_drivers"]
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

        # Collapsible 10-day environmental features table
        with st.expander("10-day environmental features", icon=":material/table_chart:"):
            st.dataframe(
                ts_df[FEATURE_TABLE_COLS],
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

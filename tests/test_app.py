"""Unit and Streamlit AppTest suite for the California Wildfire Forecast app."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from services.explain import build_shap_bar_option, explain_prediction
from services.features import (
    build_feature_timeseries,
    fahrenheit_to_celsius,
    get_season,
)
from services.locations import (
    CALIFORNIA_WUI_PRESETS,
    DEFAULT_PRESET_NAMES,
    classify_risk,
)
from services.model import get_feature_names, predict_fire, predict_fire_series
from services.modis import _load_service_account_info
from services.weather import _convert_daily_record


def _sample_weather_10d() -> list[dict]:
    """Generate 10 consecutive days (7 historical + 3 forecast) of synthetic weather."""
    return [
        {
            "DATE": f"2026-08-{day:02d}",
            "PERIOD": "Historical" if day < 8 else "Forecast",
            "PRECIPITATION": 0.1 if day == 1 else 0.0,
            "MAX_TEMP": 84.0 + (day % 4),
            "MIN_TEMP": 58.0,
            "AVG_WIND_SPEED": 9.5 + (day % 3),
            "DAY_OF_YEAR": 212 + day,
            "MONTH": 8,
        }
        for day in range(1, 11)
    ]


class FeaturePipelineTests(unittest.TestCase):
    """Pure unit tests for unit conversions, rolling features, and SHAP."""

    def test_weather_unit_conversion(self) -> None:
        rec = _convert_daily_record(
            date_str="2026-07-04",
            precip_mm=25.4,
            tmax_c=30.0,
            tmin_c=15.0,
            wind_kmh=16.0934,
            period="Forecast",
        )
        self.assertAlmostEqual(rec["PRECIPITATION"], 1.0, places=2)
        self.assertAlmostEqual(rec["MAX_TEMP"], 86.0, places=2)
        self.assertAlmostEqual(rec["MIN_TEMP"], 59.0, places=2)
        self.assertAlmostEqual(rec["AVG_WIND_SPEED"], 10.0, places=1)
        self.assertEqual(rec["MONTH"], 7)
        self.assertEqual(rec["PERIOD"], "Forecast")

    def test_lst_c_fallback_converts_fahrenheit_to_celsius(self) -> None:
        self.assertAlmostEqual(fahrenheit_to_celsius(68.0), 20.0, places=2)
        days = _sample_weather_10d()[:1]
        days[0]["MAX_TEMP"] = 77.0
        days[0]["MIN_TEMP"] = 59.0  # avg = 68 °F -> 20 °C
        df = build_feature_timeseries(
            days,
            modis={"NDVI": 0.45, "EVI": 0.25, "LST_C": None},
            fire_last_7=0,
        )
        self.assertAlmostEqual(float(df.iloc[0]["LST_C"]), 20.0, places=2)

    def test_deduplication_and_rolling_features(self) -> None:
        days = _sample_weather_10d()
        # Reverse order + duplicate final date
        messy = list(reversed(days)) + [days[-1]]
        df = build_feature_timeseries(
            messy,
            modis={"NDVI": 0.52, "EVI": 0.24, "LST_C": 29.5},
            fire_last_7=2,
        )
        self.assertEqual(len(df), 10)
        self.assertTrue(df["DATE"].is_unique)
        self.assertTrue(df["DATE"].is_monotonic_increasing)
        self.assertEqual(int((df["PERIOD"] == "Historical").sum()), 7)
        self.assertEqual(int((df["PERIOD"] == "Forecast").sum()), 3)

        expected_features = get_feature_names()
        self.assertEqual(len(expected_features), 18)
        for col in expected_features:
            self.assertIn(col, df.columns)

        # Day 1 had 0.1 in precip; by day 8 (rolling 7 days = days 2..8), mean is 0.0
        self.assertAlmostEqual(float(df.iloc[7]["roll_precip_7"]), 0.0, places=5)
        self.assertAlmostEqual(float(df.iloc[6]["roll_precip_7"]), 0.1 / 7.0, places=5)

    def test_season_mapping_and_risk_bands(self) -> None:
        self.assertEqual(get_season(1), 0)
        self.assertEqual(get_season(4), 1)
        self.assertEqual(get_season(7), 2)
        self.assertEqual(get_season(10), 3)

        self.assertEqual(classify_risk(0.10)["level"], "Low")
        self.assertEqual(classify_risk(0.35)["level"], "Moderate")
        self.assertEqual(classify_risk(0.75)["level"], "High")

    def test_shap_consistency_with_model_probability(self) -> None:
        df = build_feature_timeseries(
            _sample_weather_10d(),
            modis={"NDVI": 0.48, "EVI": 0.21, "LST_C": 28.0},
            fire_last_7=1,
        )
        probs = predict_fire_series(df)
        self.assertEqual(len(probs), 10)

        row = df.iloc[-1].to_dict()
        single_prob = predict_fire(row)
        self.assertAlmostEqual(float(probs[-1]), single_prob, places=6)

        shap_out = explain_prediction(row, top_n=8)
        self.assertAlmostEqual(shap_out["probability"], single_prob, places=4)
        self.assertEqual(len(shap_out["top_drivers"]), 8)

        option, chart_df = build_shap_bar_option(shap_out["top_drivers"])
        self.assertEqual(len(chart_df), 8)
        self.assertIn("dataset", option)

    def test_gee_secrets_supports_gee_credentials_and_table_formats(self) -> None:
        sample_json = (
            '{\n'
            '  "type": "service_account",\n'
            '  "project_id": "wildfire-prediction-477513",\n'
            '  "client_email": "wildfire-stremlit@wildfire-prediction-477513.iam.gserviceaccount.com",\n'
            '  "private_key": "-----BEGIN PRIVATE KEY-----\\nFAKE\\n-----END PRIVATE KEY-----\\n"\n'
            '}'
        )
        with patch("streamlit.secrets", {"GEE": {"credentials": sample_json}}):
            info = _load_service_account_info()
            self.assertIsNotNone(info)
            assert info is not None
            self.assertEqual(info["project_id"], "wildfire-prediction-477513")
            self.assertEqual(
                info["client_email"],
                "wildfire-stremlit@wildfire-prediction-477513.iam.gserviceaccount.com",
            )
            self.assertIn("BEGIN PRIVATE KEY", info["private_key"])

        with patch(
            "streamlit.secrets",
            {
                "GEE_SERVICE_ACCOUNT": {
                    "project_id": "wildfire-prediction-477513",
                    "client_email": "sa@wildfire-prediction-477513.iam.gserviceaccount.com",
                }
            },
        ):
            info2 = _load_service_account_info()
            self.assertIsNotNone(info2)
            assert info2 is not None
            self.assertEqual(info2["client_email"], "sa@wildfire-prediction-477513.iam.gserviceaccount.com")


class StreamlitAppTests(unittest.TestCase):
    """Headless Streamlit AppTest UI behavior tests."""

    def test_default_load_and_custom_location_form(self) -> None:
        fake_weather = _sample_weather_10d()
        fake_modis = {"NDVI": 0.51, "EVI": 0.23, "LST_C": 24.5}
        fake_fire = {"count": 1, "source": "Google Earth Engine FIRMS", "status": "ok"}

        with (
            patch("services.weather.fetch_weather_forecast", return_value=fake_weather),
            patch("services.modis.fetch_modis", return_value=fake_modis),
            patch("services.fire.fetch_fire_activity", return_value=fake_fire),
        ):
            app_path = str(Path(__file__).resolve().parent.parent / "app.py")
            at = AppTest.from_file(app_path, default_timeout=15).run()
            self.assertFalse(at.exception, msg=f"App raised on load: {at.exception}")

            # 3 top KPI metrics + (2 default regions * 3 forecast days) = 9 metrics
            self.assertEqual(len(at.metric), 3 + len(DEFAULT_PRESET_NAMES) * 3)
            # 2 default regions * (10-day trend + SHAP bar) = 4 ECharts
            self.assertEqual(len(at.echarts_chart), len(DEFAULT_PRESET_NAMES) * 2)

            # Submit custom coordinate form
            at.text_input(key="custom_name_input").set_value("Big Sur Coast")
            at.number_input(key="custom_lat_input").set_value(36.27)
            at.number_input(key="custom_lon_input").set_value(-121.81)
            at.form_submit_button[0].click().run()

            self.assertFalse(at.exception, msg=f"App raised after custom point: {at.exception}")
            # 3 top KPI metrics + ((default + 1 custom) regions * 3 forecast days)
            expected_regions = len(DEFAULT_PRESET_NAMES) + 1
            self.assertEqual(len(at.metric), 3 + expected_regions * 3)
            self.assertEqual(len(at.echarts_chart), expected_regions * 2)

            # Verify preset catalog count
            self.assertEqual(len(CALIFORNIA_WUI_PRESETS), 5)


if __name__ == "__main__":
    unittest.main()

# Thesis Model Benchmark & SHAP Explainability

This document summarizes **Chapter 3** of [`thesis-wildfire-prediction-2026.pdf`](thesis/thesis-wildfire-prediction-2026.pdf): the quantitative comparison of **8 machine learning classifiers** and why **XGBoost** was selected for live deployment in this repository.

---

## 1. Eight-Model Quantitative Benchmark (Table 3.1)

All models were evaluated on the held-out test set using multiple complementary metrics to account for class imbalance:

| Model | Accuracy | F1-Score | ROC-AUC | Precision | Recall | Log Loss | Avg Precision (AP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** *(Selected)* | 86.4% | 0.856 | **0.981** | 0.748 | **1.000** | **0.284** | **0.971** |
| **LightGBM** | 85.1% | 0.845 | 0.976 | 0.732 | **1.000** | 0.301 | 0.963 |
| **Random Forest** | **87.9%** | **0.858** | 0.956 | 0.821 | 0.898 | 0.316 | 0.934 |
| **CatBoost** | 78.8% | 0.792 | 0.937 | 0.658 | 0.995 | 0.433 | 0.905 |
| **MLP** | 84.0% | 0.796 | 0.928 | **0.824** | 0.770 | 0.330 | 0.897 |
| **Logistic Regression** | 81.6% | 0.780 | 0.907 | 0.756 | 0.805 | 0.392 | 0.874 |
| **Decision Tree** | 80.5% | 0.786 | 0.908 | 0.708 | 0.885 | 0.356 | 0.854 |
| **SVM** | 82.0% | 0.792 | 0.904 | 0.746 | 0.844 | 0.392 | 0.840 |

### Why XGBoost Was Selected for Live Deployment
- **Highest ROC-AUC (`0.981`) & Average Precision (`0.971`):** Strongest probability ranking and threshold discrimination across the full risk spectrum.
- **Lowest Log Loss (`0.284`):** Best-calibrated probability estimates among all 8 models.
- **Perfect Test Recall (`1.000`):** Missed zero wildfire events on the held-out test set—critical for an early-warning decision-support tool.
- **Native `shap.TreeExplainer` Support:** Enables exact, fast log-odds feature attributions in the live Streamlit dashboard.

---

## 2. ROC, Precision–Recall & Multi-Metric Curves

| ROC Curve Comparison | Precision–Recall Curve Comparison | Multi-Metric Radar |
| :---: | :---: | :---: |
| <img src="thesis/assets/roc_curve_comparison.png" alt="ROC Curve Comparison" width="280" /> | <img src="thesis/assets/PR_curve_comparison.png" alt="Precision-Recall Curve Comparison" width="280" /> | <img src="thesis/assets/model_metrics_radar.png" alt="Model Metrics Radar Chart" width="280" /> |

### Confusion Matrices (Top 3 Gradient Boosting / Ensemble Models)

| XGBoost | Random Forest | CatBoost |
| :---: | :---: | :---: |
| <img src="thesis/assets/XGB_confu.png" alt="XGBoost Confusion Matrix" width="260" /> | <img src="thesis/assets/RF_confu.png" alt="Random Forest Confusion Matrix" width="260" /> | <img src="thesis/assets/cat_confu.png" alt="CatBoost Confusion Matrix" width="260" /> |

---

## 3. Feature Importance & SHAP Explainability

Across both Random Forest feature importance and XGBoost SHAP values, **7-day rolling fire history (`fire_last_7`)** and **Land Surface Temperature (`LST_C`)** emerge as the strongest predictors, followed by air temperature (`MIN_TEMP`, `MAX_TEMP`), seasonal encoding (`DAY_OF_YEAR`), `dryness`, and 3–7 day rolling weather/vegetation features (`roll_evi_3`, `roll_precip_7`, `roll_temp_range_7`).

| Feature Importance Ranking | SHAP Summary Plot |
| :---: | :---: |
| <img src="thesis/assets/feature_importance_barplot.png" alt="Feature Importance Barplot" width="420" /> | <img src="thesis/assets/shap_summary_plot.png" alt="SHAP Summary Plot" width="420" /> |

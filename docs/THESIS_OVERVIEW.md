# Thesis Overview — Wildfire Prediction Using Weather & Seasonal Data

This repository is the **official live software implementation** of our **B.Sc. Final-Year Thesis** submitted to the **Department of Computer Science and Engineering**, **Shanto-Mariam University of Creative Technology (SMUCT)**, Dhaka, Bangladesh.

> **Full Thesis PDF:** [`docs/thesis/thesis-wildfire-prediction-2026.pdf`](thesis/thesis-wildfire-prediction-2026.pdf)

---

## Thesis Metadata

| Field | Details |
| :--- | :--- |
| **Title** | *Machine Learning Approaches for Wildfire Prediction Using Weather and Seasonal Data* |
| **Degree** | Bachelor of Science (B.Sc.) in Computer Science and Engineering |
| **Authors** | **Kazi Shah Hamza** (`ID: 221071049`) & **Aisha Azad Aspiya** (`ID: 221071016`) |
| **Supervisor** | **Md. Tousif Hasan Lavlu**, Lecturer, Department of CSE & CSIT, SMUCT |
| **Head of Department** | **Faisal Imran**, Head & Associate Professor, Department of CSE & CSIT, SMUCT |
| **External Examiner** | **Sakhor Das Opi**, Lecturer, Department of CSE & CSIT, SMUCT |
| **Date & Institution** | February 2026 — Shanto-Mariam University of Creative Technology (SMUCT), Dhaka, Bangladesh |

---

## Abstract Summary

Wildfires have intensified worldwide due to climate change and human activity, creating an urgent need for interpretable early risk-mitigation systems. This research proposes a machine learning framework for predicting daily wildfire occurrence (`Fire-Start-Day`) in **California** by integrating multi-source environmental datasets (meteorological observations, satellite vegetation & land surface temperature indices, and historical fire records).

Key contributions of the thesis:
1. **Multi-Source Data Integration:** Aligned and merged meteorological, satellite (`NDVI`, `EVI`, `LST_C`), and active-fire (`fire_last_7`) records into a unified daily 18-feature dataset.
2. **8-Model Comparative Benchmark:** Evaluated **XGBoost**, **LightGBM**, **Random Forest**, **CatBoost**, **MLP**, **Logistic Regression**, **Decision Tree**, and **SVM** across Accuracy, F1-Score, ROC-AUC, Precision, Recall, Log Loss, and Average Precision (AP).
3. **Explainable AI (XAI) with SHAP:** Applied `shap.TreeExplainer` to quantify feature contributions and verify that 7-day rolling fire history (`fire_last_7`), Land Surface Temperature (`LST_C`), and rolling weather/vegetation memory drive predictions.
4. **Live Decision-Support Web App:** Deployed the best-performing **XGBoost** classifier (`models/xgboost_wildfire_app.pkl`) in this **Streamlit** multipage application powered by live **Open-Meteo**, **NASA MODIS**, and **NASA FIRMS** feeds.

---

## Documentation Index

- **[Thesis Overview](THESIS_OVERVIEW.md)** *(this document)* — Academic metadata, abstract, and full PDF link.
- **[Dataset & Feature Engineering](THESIS_DATASET_AND_FEATURES.md)** — 20-year California study area, data merging, EDA figures, and the 18-feature schema.
- **[Model Benchmark & Explainability](THESIS_MODEL_BENCHMARK.md)** — 8-model quantitative comparison, ROC/PR curves, confusion matrices, and SHAP analysis.
- **[Full Thesis PDF](thesis/thesis-wildfire-prediction-2026.pdf)** — Complete 70-page B.Sc. thesis manuscript.

---

## Citation

```bibtex
@thesis{hamza2026wildfire,
  author  = {Hamza, Kazi Shah and Aspiya, Aisha Azad},
  title   = {Machine Learning Approaches for Wildfire Prediction Using Weather and Seasonal Data},
  school  = {Shanto-Mariam University of Creative Technology (SMUCT)},
  type    = {B.Sc. Thesis},
  year    = {2026},
  month   = {February},
  address = {Dhaka, Bangladesh}
}
```

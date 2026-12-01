# ❤️ Heart Health Risk & "What-If" Lifestyle Simulator

[![Streamlit App]](https://heart-risk-simulator.streamlit.app/)

An interactive machine learning web application that estimates cardiovascular disease risk from clinical and daily lifestyle indicators, explains the top personal risk factors using **SHAP (Explainable AI)**, and lets users simulate how habit changes reduce their risk in real time.

## Key Features
- **Instant Risk Screening:** Predicts cardiovascular risk probability using an **XGBoost Classifier** trained on 253,680 health survey records (BRFSS).
- **Personal AI Explanations:** Uses **SHAP (`TreeExplainer`)** to visualize which specific factors push a user's risk up or down.
- **"What-If" Recovery Simulator:** Interactive sliders and toggles showing live risk reduction from exercise, weight management, and blood pressure/cholesterol control.

## Tech Stack
- **Machine Learning & Explainability:** Python, XGBoost, Scikit-learn, SHAP
- **Web App & Visualization:** Streamlit, Plotly, Pandas, NumPy

import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Heart Risk & What-If Health Simulator",
    page_icon="❤️",
    layout="wide"
)

# Load Saved Model & Feature Names
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else r"D:\INT234  PREDICTIVE ANALYTICS\health_risk_simulator"
MODEL_PATH = os.path.join(BASE_DIR, "models", "heart_xgb_model.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_names.joblib")

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    explainer = shap.TreeExplainer(model)
    return model, feature_names, explainer

model, feature_names, explainer = load_assets()

# Header
st.title("❤️ Heart Health Risk & 'What-If' Lifestyle Simulator")
st.markdown(
    "Enter your basic health and daily habit details below. The AI model estimates your "
    "cardiovascular risk, shows **which exact factors** drive your score, and lets you simulate "
    "how lifestyle improvements lower your risk."
)
st.divider()

# Age Bracket Mapping (BRFSS 1-13 Scale)
AGE_GROUPS = {
    "18–24 years": 1, "25–29 years": 2, "30–34 years": 3, "35–39 years": 4,
    "40–44 years": 5, "45–49 years": 6, "50–54 years": 7, "55–59 years": 8,
    "60–64 years": 9, "65–69 years": 10, "70–74 years": 11, "75–79 years": 12,
    "80+ years": 13
}

GEN_HEALTH_MAP = {
    "1 - Excellent": 1,
    "2 - Very Good": 2,
    "3 - Good": 3,
    "4 - Fair": 4,
    "5 - Poor": 5
}

# Two-Column Layout: Inputs on Left, Results & Simulator on Right
col_input, col_output = st.columns([1.1, 1.4], gap="large")

with col_input:
    st.subheader("1. Your Current Health Profile")

    c1, c2 = st.columns(2)
    with c1:
        sex = st.selectbox("Biological Sex", ["Male", "Female"])
        age_label = st.selectbox("Age Group", list(AGE_GROUPS.keys()), index=4)
        height_cm = st.number_input("Height (cm)", min_value=120, max_value=220, value=170)
    with c2:
        weight_kg = st.number_input("Weight (kg)", min_value=35, max_value=200, value=72)
        gen_hlth_label = st.selectbox("Overall General Health", list(GEN_HEALTH_MAP.keys()), index=2)
        bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
        st.metric("Calculated BMI", f"{bmi} kg/m²")

    st.markdown("**Medical History**")
    m1, m2 = st.columns(2)
    with m1:
        high_bp = st.checkbox("High Blood Pressure")
        high_chol = st.checkbox("High Cholesterol")
        stroke = st.checkbox("Past Stroke History")
    with m2:
        diabetes_status = st.selectbox("Diabetes Status", ["No", "Pre-diabetes", "Yes"])
        diff_walk = st.checkbox("Difficulty Walking / Climbing Stairs")
        chol_check = st.checkbox("Cholesterol Checked in Last 5 Yrs", value=True)

    st.markdown("**Daily Habits & Lifestyle**")
    h1, h2 = st.columns(2)
    with h1:
        phys_activity = st.checkbox("Regular Physical Activity (Past 30 Days)", value=True)
        fruits = st.checkbox("Eat Fruit Daily", value=True)
        veggies = st.checkbox("Eat Vegetables Daily", value=True)
    with h2:
        smoker = st.checkbox("Smoked 100+ Cigarettes in Lifetime")
        hvy_alcohol = st.checkbox("Heavy Alcohol Consumption")

    with st.expander("Optional Details (Health Days & Access)"):
        phys_hlth_days = st.slider("Days Physical Health Was Not Good (Last 30 Days)", 0, 30, 2)
        ment_hlth_days = st.slider("Days Mental Health / Stress Was Not Good (Last 30 Days)", 0, 30, 3)
        any_healthcare = st.checkbox("Have Any Health Coverage", value=True)
        no_doc_cost = st.checkbox("Skipped Doctor Due to Cost in Past Year")
        education = st.slider("Education Level (1=Elementary to 6=College Grad)", 1, 6, 5)
        income = st.slider("Household Income Tier (1=Lowest to 8=Highest)", 1, 8, 5)

# Build Feature Dictionary Matching Exact Training Columns
diabetes_val = 0 if diabetes_status == "No" else (1 if diabetes_status == "Pre-diabetes" else 2)

user_data = {
    "HighBP": int(high_bp),
    "HighChol": int(high_chol),
    "CholCheck": int(chol_check),
    "BMI": bmi,
    "Smoker": int(smoker),
    "Stroke": int(stroke),
    "Diabetes": diabetes_val,
    "PhysActivity": int(phys_activity),
    "Fruits": int(fruits),
    "Veggies": int(veggies),
    "HvyAlcoholConsump": int(hvy_alcohol),
    "AnyHealthcare": int(any_healthcare),
    "NoDocbcCost": int(no_doc_cost),
    "GenHlth": GEN_HEALTH_MAP[gen_hlth_label],
    "MentHlth": ment_hlth_days,
    "PhysHlth": phys_hlth_days,
    "DiffWalk": int(diff_walk),
    "Sex": 1 if sex == "Male" else 0,
    "Age": AGE_GROUPS[age_label],
    "Education": education,
    "Income": income
}

input_df = pd.DataFrame([user_data])[feature_names]

# Predict Baseline Probability
risk_prob = float(model.predict_proba(input_df)[0][1]) * 100

with col_output:
    st.subheader("2. Your Predicted Cardiovascular Risk")

    if risk_prob < 25:
        st.success(f"🟢 **LOW RISK — {risk_prob:.1f}% Estimated Risk Score**\n\nYour current health profile shows low statistical risk compared to the general population.")
    elif risk_prob < 55:
        st.warning(f"🟡 **MODERATE RISK — {risk_prob:.1f}% Estimated Risk Score**\n\nSome health or lifestyle indicators are pushing your risk upward. Use the simulator below to see how targeted changes help.")
    else:
        st.error(f"🔴 **HIGH RISK — {risk_prob:.1f}% Estimated Risk Score**\n\nMultiple clinical or lifestyle factors significantly elevate your risk. Consider consulting a doctor and testing improvements below.")

    # SHAP Explanation Chart
    st.subheader("3. Why Is Your Score At This Level? (AI Explanation)")
    shap_vals = explainer.shap_values(input_df)[0]

    readable_names = {
        "HighBP": "High Blood Pressure",
        "HighChol": "High Cholesterol",
        "CholCheck": "Recent Cholesterol Check",
        "BMI": "Body Mass Index (BMI)",
        "Smoker": "Smoking History",
        "Stroke": "Past Stroke",
        "Diabetes": "Diabetes Status",
        "PhysActivity": "Regular Exercise",
        "Fruits": "Daily Fruit Intake",
        "Veggies": "Daily Vegetable Intake",
        "HvyAlcoholConsump": "Heavy Alcohol Use",
        "AnyHealthcare": "Healthcare Access",
        "NoDocbcCost": "Missed Doctor (Cost)",
        "GenHlth": "General Health Rating",
        "MentHlth": "Poor Mental Health Days",
        "PhysHlth": "Poor Physical Health Days",
        "DiffWalk": "Difficulty Walking",
        "Sex": "Biological Sex",
        "Age": "Age Group",
        "Education": "Education Level",
        "Income": "Income Tier"
    }

    shap_df = pd.DataFrame({
        "Factor": [readable_names.get(f, f) for f in feature_names],
        "Impact": shap_vals
    })
    shap_df["AbsImpact"] = shap_df["Impact"].abs()
    top_shap = shap_df.sort_values("AbsImpact", ascending=False).head(8).sort_values("Impact")
    top_shap["Effect"] = np.where(top_shap["Impact"] > 0, "Increases Risk", "Lowers Risk")

    fig = px.bar(
        top_shap,
        x="Impact",
        y="Factor",
        orientation="h",
        color="Effect",
        color_discrete_map={"Increases Risk": "#e63946", "Lowers Risk": "#2a9d8f"},
        title="Top 8 Personal Factors Driving Your Prediction"
    )
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="", xaxis_title="SHAP Risk Contribution")
    st.plotly_chart(fig, use_container_width=True)

    # Interactive "What-If" Recovery Simulator
    st.divider()
    st.subheader("4. 'What-If' Lifestyle Recovery Simulator")
    st.caption("Adjust these modifiable habits to see how much your risk drops:")

    s1, s2 = st.columns(2)
    with s1:
        sim_weight = st.slider("Target Weight (kg)", 40, 180, int(weight_kg))
        sim_exercise = st.checkbox("Commit to Regular Exercise", value=phys_activity)
        sim_bp = st.checkbox("Control Blood Pressure (Normal)", value=not high_bp)
    with s2:
        sim_chol = st.checkbox("Control Cholesterol (Normal)", value=not high_chol)
        sim_smoke = st.checkbox("Quit / Avoid Smoking", value=not smoker)
        sim_diet = st.checkbox("Eat Fruits & Veggies Daily", value=(fruits and veggies))

    sim_data = user_data.copy()
    sim_data["BMI"] = round(sim_weight / ((height_cm / 100) ** 2), 1)
    sim_data["PhysActivity"] = int(sim_exercise)
    sim_data["HighBP"] = int(not sim_bp)
    sim_data["HighChol"] = int(not sim_chol)
    sim_data["Smoker"] = int(not sim_smoke)
    sim_data["Fruits"] = int(sim_diet)
    sim_data["Veggies"] = int(sim_diet)

    sim_df = pd.DataFrame([sim_data])[feature_names]
    sim_prob = float(model.predict_proba(sim_df)[0][1]) * 100
    diff = sim_prob - risk_prob

    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Current Risk Score", f"{risk_prob:.1f}%")
    m_col2.metric(
        "Simulated Risk Score",
        f"{sim_prob:.1f}%",
        delta=f"{diff:.1f}%",
        delta_color="inverse"
    )

st.caption("⚠️ Educational screening tool powered by XGBoost & SHAP on BRFSS health data. Not a substitute for professional medical diagnosis.")

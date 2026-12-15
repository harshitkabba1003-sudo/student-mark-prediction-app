import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import subprocess
import sys

st.set_page_config(
    page_title="Student Mark Prediction System",
    page_icon="🎓",
    layout="wide"
)

# Auto-train models if not present
if not os.path.exists("rf_student_model.pkl"):
    subprocess.run([sys.executable, "train_model.py"], check=True)

rf_model = joblib.load("rf_student_model.pkl")
lr_model = joblib.load("lr_student_model.pkl")
metrics = joblib.load("model_metrics.pkl")
df = pd.read_csv("student_performance.csv")

# Custom Styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1b365d 0%, #0f766e 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-left: 5px solid #0f766e;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h2 style="margin:0;">🎓 Student Mark Prediction Application</h2>
    <p style="margin:0.3rem 0 0 0; opacity:0.9;">
        IT Workshop Minor Project | CGC College of Engineering, Landran (Dept. of CSE)
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Inputs
st.sidebar.header("📋 Enter Student Academic Details")
study_hours = st.sidebar.slider("Daily Study Hours", 1.0, 10.0, 5.5, 0.5)
attendance = st.sidebar.slider("Attendance Percentage (%)", 50.0, 100.0, 85.0, 1.0)
previous_score = st.sidebar.slider("Previous Exam Score (/100)", 35.0, 100.0, 74.0, 1.0)
assignments = st.sidebar.slider("Assignments Completed (out of 10)", 0, 10, 8, 1)
sleep_hours = st.sidebar.slider("Average Sleep Hours / Night", 4.0, 10.0, 7.0, 0.5)
extracurricular = st.sidebar.selectbox("Extracurricular Participation", ["No", "Yes"])
model_choice = st.sidebar.radio("Select Regression Model", ["Random Forest (200 Trees)", "Linear Regression (Baseline)"])

extra_val = 1 if extracurricular == "Yes" else 0

input_df = pd.DataFrame([{
    "Study_Hours": study_hours,
    "Attendance_Percentage": attendance,
    "Previous_Score": previous_score,
    "Assignments_Completed": assignments,
    "Sleep_Hours": sleep_hours,
    "Extracurricular": extra_val
}])

# Grade & Remark Helper
def get_grade_and_advice(score):
    if score >= 90:
        return "A+ (Outstanding)", "Excellent consistency! Maintain current study and sleep routine."
    elif score >= 80:
        return "A (Excellent)", "Strong academic standing. Focus on mock tests to push into A+."
    elif score >= 70:
        return "B+ (Very Good)", "Good performance. Increasing daily study hours slightly can boost marks."
    elif score >= 60:
        return "B (Above Average)", "Moderate performance. Improve assignment completion and attendance."
    elif score >= 50:
        return "C (Average)", "At risk of average results. Increase focused study hours and revision."
    else:
        return "D / F (Needs Attention)", "High academic risk. Immediate improvement in attendance and study schedule needed."

# Prediction
selected_model = rf_model if "Random Forest" in model_choice else lr_model
predicted_mark = float(np.clip(selected_model.predict(input_df)[0], 0, 100))
grade, advice = get_grade_and_advice(predicted_mark)

# Main Dashboard Tabs
tab1, tab2, tab3 = st.tabs(["🎯 Live Prediction", "📊 Model Evaluation & Comparison", "📁 Dataset & Batch Prediction"])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Predicted Final Marks", f"{predicted_mark:.2f} / 100", f"{predicted_mark - previous_score:+.1f} vs Prev")
    with col2:
        st.metric("Predicted Grade", grade.split(" ")[0], grade)
    with col3:
        st.metric("Active Model", "Random Forest" if "Random Forest" in model_choice else "Linear Regression")

    st.info(f"**Academic Recommendation:** {advice}")

    st.subheader("Input Feature Summary")
    st.dataframe(input_df, use_container_width=True)

with tab2:
    st.subheader("Model Comparison on 20% Unseen Test Data (300 Records)")
    comp_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
    st.table(comp_df)

    c1, c2 = st.columns(2)
    with c1:
        st.write("**R² Score Comparison (Higher is Better)**")
        st.bar_chart(comp_df.set_index("Model")["R2"])
    with c2:
        st.write("**MAE Comparison in Marks (Lower is Better)**")
        st.bar_chart(comp_df.set_index("Model")["MAE"])

    st.subheader("Feature Importance (Random Forest)")
    feat_imp = pd.Series(rf_model.feature_importances_, index=input_df.columns).sort_values(ascending=False)
    st.bar_chart(feat_imp)

with tab3:
    st.subheader("Sample Training Dataset (1,500 Student Records)")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Batch CSV Prediction")
    uploaded_file = st.file_uploader("Upload student CSV (columns: Study_Hours, Attendance_Percentage, Previous_Score, Assignments_Completed, Sleep_Hours, Extracurricular)", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        batch_df["Predicted_Marks"] = np.clip(np.round(rf_model.predict(batch_df), 2), 0, 100)
        st.dataframe(batch_df, use_container_width=True)
        st.download_button("Download Predictions CSV", batch_df.to_csv(index=False), "predicted_student_marks.csv", "text/csv")

st.markdown("---")
st.caption("Developed by: Harshit Kabba (2533966), Harshit Kumar (2533967), Harsh Garg (2533962) | Guided by: Dr. Ekta Gupta")

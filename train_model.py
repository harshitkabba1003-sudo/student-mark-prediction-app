import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Generate realistic synthetic dataset (1,500 records)
np.random.seed(42)
n_samples = 1500

study_hours = np.round(np.random.uniform(1.0, 10.0, n_samples), 1)
attendance = np.round(np.random.uniform(55.0, 100.0, n_samples), 1)
previous_score = np.round(np.random.uniform(40.0, 98.0, n_samples), 1)
assignments_completed = np.random.randint(3, 11, n_samples)
sleep_hours = np.round(np.random.uniform(4.5, 9.0, n_samples), 1)
extracurricular = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])

# Realistic non-linear relationship + noise
sleep_penalty = np.where(sleep_hours < 6.0, -3.5, np.where(sleep_hours > 8.5, -1.5, 1.5))
final_marks = (
    0.35 * previous_score
    + 3.2 * study_hours
    + 0.22 * attendance
    + 1.3 * assignments_completed
    + sleep_penalty
    + 1.2 * extracurricular
    + np.random.normal(0, 3.2, n_samples)
)
final_marks = np.clip(np.round(final_marks, 1), 0, 100)

df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance_Percentage": attendance,
    "Previous_Score": previous_score,
    "Assignments_Completed": assignments_completed,
    "Sleep_Hours": sleep_hours,
    "Extracurricular": extracurricular,
    "Final_Marks": final_marks
})

df.to_csv("student_performance.csv", index=False)

# 2. Train-Test Split (80:20)
X = df.drop("Final_Marks", axis=1)
y = df["Final_Marks"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 3. Train Linear Regression (Baseline)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

# 4. Train Random Forest Regressor (200 Estimators)
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

# 5. Evaluate Models
metrics = {
    "Linear Regression": {
        "R2": round(r2_score(y_test, lr_preds), 3),
        "MAE": round(mean_absolute_error(y_test, lr_preds), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, lr_preds)), 2)
    },
    "Random Forest": {
        "R2": round(r2_score(y_test, rf_preds), 3),
        "MAE": round(mean_absolute_error(y_test, rf_preds), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, rf_preds)), 2)
    }
}

print("Model Evaluation Metrics:", metrics)

# 6. Save artifacts
joblib.dump(rf_model, "rf_student_model.pkl")
joblib.dump(lr_model, "lr_student_model.pkl")
joblib.dump(metrics, "model_metrics.pkl")
print("Models and dataset saved successfully!")

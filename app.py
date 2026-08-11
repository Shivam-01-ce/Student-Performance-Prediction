import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("🎓 AI-Based Student Performance Prediction")

# Sample training data
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "attendance": [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    "previous_marks": [40, 45, 50, 55, 60, 65, 70, 75, 80, 85],
    "final_marks": [42, 47, 52, 58, 63, 68, 73, 78, 84, 90]
}

df = pd.DataFrame(data)

# Input features
X = df[["study_hours", "attendance", "previous_marks"]]

# Target
y = df["final_marks"]

# Train ML model
model = LinearRegression()
model.fit(X, y)

st.write("Enter student details:")

study_hours = st.number_input(
    "Study Hours per Day", 0.0, 12.0, 4.0
)

attendance = st.number_input(
    "Attendance (%)", 0.0, 100.0, 75.0
)

previous_marks = st.number_input(
    "Previous Marks (%)", 0.0, 100.0, 60.0
)

if st.button("Predict Performance"):

    prediction = model.predict(
        [[study_hours, attendance, previous_marks]]
    )[0]

    prediction = max(0, min(100, prediction))

    st.success(f"Predicted Final Marks: {prediction:.2f}%")

    if prediction >= 80:
        st.info("Performance: Excellent 🟢")
    elif prediction >= 60:
        st.info("Performance: Good 🟡")
    else:
        st.warning("Performance: Needs Improvement 🔴")
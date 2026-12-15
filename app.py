import streamlit as st
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.title("Student Mental Health Risk Predictor")
st.write("Predicts the risk of depression from academic, lifestyle and family factors. "
         "This is a machine learning demo, **not a medical diagnosis**.")


# Train the same model as the notebook (cached, so it only runs once)
@st.cache_resource
def train_model():
    df = pd.read_csv("dataset/student_depression_dataset.csv")
    data = df.drop(columns=["id", "City", "Profession", "Work Pressure", "Job Satisfaction", "Degree"])
    data = data[data["Financial Stress"] != "?"]
    data["Financial Stress"] = data["Financial Stress"].astype(float)
    data["Sleep Duration"] = data["Sleep Duration"].str.strip("'")
    data = data[data["Sleep Duration"] != "Others"]
    data = data.rename(columns={"Have you ever had suicidal thoughts ?": "Suicidal Thoughts",
                                "Family History of Mental Illness": "Family History"})
    X = pd.get_dummies(data.drop(columns="Depression"), drop_first=True).astype(float)
    y = data["Depression"]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)
    return model, X.columns


model, columns = train_model()

# Input form
col1, col2 = st.columns(2)
gender = col1.selectbox("Gender", ["Male", "Female"])
age = col2.slider("Age", 18, 40, 21)
academic_pressure = col1.slider("Academic pressure (1 = low, 5 = high)", 1, 5, 3)
financial_stress = col2.slider("Financial stress (1 = low, 5 = high)", 1, 5, 3)
study_satisfaction = col1.slider("Study satisfaction (1 = low, 5 = high)", 1, 5, 3)
cgpa = col2.number_input("CGPA (out of 10)", 0.0, 10.0, 7.5, step=0.1)
study_hours = col1.slider("Work/study hours per day", 0, 12, 6)
sleep = col2.selectbox("Sleep duration", ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"])
diet = col1.selectbox("Dietary habits", ["Healthy", "Moderate", "Unhealthy"])
family = col2.selectbox("Family history of mental illness", ["No", "Yes"])
suicidal = col1.selectbox("Ever had suicidal thoughts?", ["No", "Yes"])

if st.button("Predict"):
    new_student = pd.DataFrame([{
        "Gender": gender, "Age": age, "Academic Pressure": academic_pressure, "CGPA": cgpa,
        "Study Satisfaction": study_satisfaction, "Sleep Duration": sleep, "Dietary Habits": diet,
        "Suicidal Thoughts": suicidal, "Work/Study Hours": study_hours,
        "Financial Stress": financial_stress, "Family History": family}])
    # Same one-hot encoding as training; missing columns are filled with 0
    new_X = pd.get_dummies(new_student).reindex(columns=columns, fill_value=0).astype(float)
    risk = model.predict_proba(new_X)[0, 1]

    st.metric("Predicted risk of depression", f"{risk:.0%}")
    if risk >= 0.5:
        st.warning("Higher risk pattern compared with students in the dataset.")
    else:
        st.success("Lower risk pattern compared with students in the dataset.")
    st.caption("If you are struggling, please talk to someone you trust or a mental health professional. "
               "In India you can call Tele-MANAS on 14416 (free, 24x7).")

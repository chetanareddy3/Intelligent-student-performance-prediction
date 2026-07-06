import streamlit as st
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# ---------------- LOAD DATA ----------------

data = pd.read_csv("student_data.csv")

# Encode labels
encoder = LabelEncoder()
data["performance"] = encoder.fit_transform(data["performance"])

# Features and Target
X = data.drop(["name", "performance"], axis=1)
y = data["performance"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# ---------------- TITLE ----------------

st.title("🎓 Intelligent Student Performance Prediction System")

st.write("AI + Evolutionary Computation Based Student Analysis")

# ---------------- STUDENT SELECTION ----------------

selected_student = st.selectbox(
    "Select Student",
    data["name"]
)

# Selected student details
student_info = data[data["name"] == selected_student]

attendance = int(student_info["attendance"].values[0])
study_hours = int(student_info["study_hours"].values[0])
assignments = int(student_info["assignments"].values[0])
internal_marks = int(student_info["internal_marks"].values[0])
participation = int(student_info["participation"].values[0])

# ---------------- STUDENT DETAILS ----------------

st.subheader("👨‍🎓 Student Details")

st.write(f"Attendance: {attendance}")
st.write(f"Study Hours: {study_hours}")
st.write(f"Assignments: {assignments}")
st.write(f"Internal Marks: {internal_marks}")
st.write(f"Participation: {participation}")

# ---------------- AUTOMATIC EVOLUTIONARY PARAMETERS ----------------

if attendance >= 85 and internal_marks >= 85:

    mutation_rate = 0.8
    selection_rate = 0.9
    population_size = 80

elif attendance >= 60 and internal_marks >= 60:

    mutation_rate = 0.5
    selection_rate = 0.6
    population_size = 50

else:

    mutation_rate = 0.2
    selection_rate = 0.3
    population_size = 20

# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙ Evolutionary Parameters")

st.sidebar.write(f"Mutation Rate: {mutation_rate}")
st.sidebar.write(f"Selection Rate: {selection_rate}")
st.sidebar.write(f"Population Size: {population_size}")

# ---------------- PREDICTION ----------------

if st.button("Predict Performance"):

    prediction = model.predict([[
        attendance,
        study_hours,
        assignments,
        internal_marks,
        participation
    ]])

    result = encoder.inverse_transform(prediction)

    st.success(f"Predicted Performance: {result[0]}")

    # Evolutionary Score
    evo_score = (
        mutation_rate +
        selection_rate +
        (population_size / 100)
    )

    st.info(f"Evolutionary Score: {round(evo_score, 2)}")

    # Suggestions
    st.subheader("💡 Improvement Suggestions")

    if result[0] == "Good":

        st.write("✅ Student is performing very well.")
        st.write("✅ Maintain consistency.")
        st.write("✅ Can participate in advanced activities.")

    elif result[0] == "Average":

        st.write("⚠ Increase study hours.")
        st.write("⚠ Improve assignment performance.")
        st.write("⚠ Focus on regular preparation.")

    else:

        st.write("❌ Improve attendance.")
        st.write("❌ Focus on internal marks.")
        st.write("❌ Practice daily learning.")
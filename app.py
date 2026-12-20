
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# 1. Load dataset
df = pd.read_csv("student_data.csv")

# 2. Separate features and target
X = df[["Study_Hours", "Attendance", "Previous_Marks"]]
y = df["Final_Marks"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "About Project"]
)

# 6. Home page
if page == "Home":

    st.title("🎓 Student Performance Prediction")

    st.write("Welcome to my AI/ML project!")

    st.header("Enter Student Details")

    study_hours = st.number_input(
        "Study Hours",
        min_value=0,
        max_value=24,
        value=6
    )

    attendance = st.number_input(
        "Attendance (%)",
        min_value=0,
        max_value=100,
        value=80
    )

    previous_marks = st.number_input(
        "Previous Marks",
        min_value=0,
        max_value=100,
        value=70
    )

    # 7. Prediction button
    if st.button("Predict Final Marks"):

        new_student = pd.DataFrame({
            "Study_Hours": [study_hours],
            "Attendance": [attendance],
            "Previous_Marks": [previous_marks]
        })

        prediction = model.predict(new_student)

        predicted_marks = prediction[0]

        # Display predicted marks
        st.subheader("Prediction Results")
        average_marks = df["Final_Marks"].mean()

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Final Marks",
                f"{predicted_marks:.2f}"
            )

        with col2:
            st.metric(
                "Class Average",
                f"{average_marks:.2f}"
            )

        average_marks = df["Final_Marks"].mean()

        if predicted_marks > average_marks:
            st.success("Above Class Average 📈")

        elif predicted_marks < average_marks:
            st.warning("Below Class Average 📉")

        else:
            st.info("Equal to Class Average")
        
        # Performance category
        if predicted_marks >= 75:
            st.write("Performance: Excellent")

        elif predicted_marks >= 60:
            st.write("Performance: Good")

        elif predicted_marks >= 40:
            st.write("Performance: Average")

        else:
            st.write("Performance: Needs Improvement")

        st.subheader("Prediction Progress")

        progress = int(predicted_marks)

        st.progress(progress)

        st.write(f"Predicted Score: {predicted_marks:.2f}/100")

        st.subheader("Prediction Summary")

        st.write(f"Study Hours: {study_hours}")
        st.write(f"Attendance: {attendance}%")
        st.write(f"Previous Marks: {previous_marks}")
        st.write(f"Predicted Final Marks: {predicted_marks:.2f}")

average_marks = df["Final_Marks"].mean()
highest_marks = df["Final_Marks"].max()
lowest_marks = df["Final_Marks"].min()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Average Marks", f"{average_marks:.2f}")

with col2:
    st.metric("Highest Marks", highest_marks)

with col3:
    st.metric("Lowest Marks", lowest_marks)
            
st.header("Student Marks Overview")

chart_data = pd.DataFrame({
    "Student": [
        "Student 1", "Student 2", "Student 3",
        "Student 4", "Student 5", "Student 6",
        "Student 7", "Student 8", "Student 9",
        "Student 10", "Student 11", "Student 12",
        "Student 13", "Student 14", "Student 15"
    ],
    "Final Marks": df["Final_Marks"]
})

st.bar_chart(
    chart_data.set_index("Student")
)

# 8. About Project page
if page == "About Project":

    st.title("About This Project")

    st.write("""
    This project uses Machine Learning to predict
    student final marks based on:

    - Study Hours
    - Attendance
    - Previous Marks

    **Algorithm used:** Linear Regression
    """)


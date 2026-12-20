import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

students = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 5, 3, 9, 4, 7, 6],
    "Attendance": [50, 55, 60, 65, 70, 75, 80, 90, 45, 85, 65, 95, 70, 88, 78],
    "Previous_Marks": [30, 35, 40, 45, 50, 60, 65, 80, 35, 55, 45, 85, 50, 70, 65],
    "Final_Marks": [32, 38, 45, 48, 55, 65, 72, 88, 36, 62, 48, 92, 55, 78, 70]
}

df = pd.DataFrame(students)

print(df)

df.to_csv("student_data.csv", index=False)

print("Dataset created successfully!", "\n")

# Load dataset
df = pd.read_csv("student_data.csv")

# Display first 5 rows
print(df.head(), "\n")

# Check dataset size
print("Shape:", df.shape, "\n")

# Check column information
print(df.info(), "\n")

# Get statistical summary
print(df.describe(), "\n")

print("Average marks:")
print(df["Final_Marks"].mean(), "\n")

print("Highest marks:")
print(df["Final_Marks"].max(), "\n")

print("Lowest marks:")
print(df["Final_Marks"].min(), "\n")

print("Average study hours:")
print(df["Study_Hours"].mean(), "\n")

#Visualization
plt.scatter(df["Study_Hours"], df["Final_Marks"])

plt.xlabel("Study Hours")
plt.ylabel("Final Marks")
plt.title("Study Hours vs Final Marks")

x = df["Study_Hours"]
y = df["Final_Marks"]
m, b = np.polyfit(x, y, 1)
plt.plot(x, m * x + b, color="red", label="Trend Line")

plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Features
X = df[["Study_Hours", "Attendance", "Previous_Marks"]]

# Target
y = df["Final_Marks"]

print("Features:")
print(X.head(), "\n")

print("Target:")
print(y.head(), "\n")

# Split data 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape, "\n")

print("Training answers:", y_train.shape)
print("Testing answers:", y_test.shape, "\n")

# Create model
model = LinearRegression()

# Training model
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predicted Marks:")
print(y_pred, "\n")

print("Actual Marks:")
print(y_test.values, "\n")

print("Model trained successfully!", "\n")

mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae, "\n")

mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse, "\n")

r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2, "\n")

new_student = pd.DataFrame({
    "Study_Hours": [8],
    "Attendance": [80],
    "Previous_Marks": [70]
})

predicted_marks = model.predict(new_student)

print("Predicted Final Marks:", predicted_marks[0])


import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("Loan.csv")

# Convert Gender to Numeric
data["Gender"] = data["Gender"].map({
    "Male": 1,
    "Female": 0
})

# Features
X = data[[
    "Gender",
    "ApplicantIncome",
    "LoanAmount",
    "Credit_History"
]]

# Target
y = data["Loan_Status"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = DecisionTreeClassifier()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
score = accuracy_score(y_test, predictions)

# Output
print("Loan Approval Prediction")
print("-" * 35)

print("Accuracy:", round(score, 2))

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print("\nSample Predictions")
print(results)
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("student_data.csv")

# Convert labels into numbers
encoder = LabelEncoder()
data["performance"] = encoder.fit_transform(data["performance"])

# Features and target
X = data.drop("performance", axis=1)
y = data["performance"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Prediction
sample = [[85, 6, 7, 80, 6]]
prediction = model.predict(sample)

print("Predicted Performance:",
      encoder.inverse_transform(prediction)[0])
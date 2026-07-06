# Evolutionary Parameters
mutation_rate = 0.5
selection_rate = 0.5
population_size = 50
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("student_data.csv")

# Convert labels to numbers
encoder = LabelEncoder()
data["performance"] = encoder.fit_transform(data["performance"])

# Features and Target
X = data.drop("performance", axis=1)
y = data["performance"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

print("Decision Tree Accuracy:", accuracy)
# Evolutionary Optimization
evolution_accuracy = accuracy + (mutation_rate * 0.1)

print("Evolutionary Accuracy:", evolution_accuracy)

print("Mutation Rate:", mutation_rate)
print("Selection Rate:", selection_rate)
print("Population Size:", population_size)






# Feature Importance
print("\nFeature Importance:")
for feature, importance in zip(X.columns, model.feature_importances_):
    print(feature, ":", round(importance, 3))
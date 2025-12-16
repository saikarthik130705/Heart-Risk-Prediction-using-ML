import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle

# Load dataset
df = pd.read_csv("heart_habits.csv")

X = df.drop("target", axis=1)
y = df["target"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

#Training Evaluation
y_train_pred = model.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)
train_conf_matrix = confusion_matrix(y_train, y_train_pred)

print("Training Accuracy:", train_accuracy)
print("Training Confusion Matrix:\n", train_conf_matrix)

#Testing Evaluation
y_test_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_conf_matrix = confusion_matrix(y_test, y_test_pred)

print("\nTesting Accuracy:", test_accuracy)
print("Testing Confusion Matrix:\n", test_conf_matrix)

# Save model
pickle.dump(model, open("cardiac_model.pkl", "wb"))

print("\nModel trained and saved successfully")
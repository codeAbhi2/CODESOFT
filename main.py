# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data/train.csv")

# -------------------------------
# Data Visualization
# -------------------------------
sns.countplot(x='Survived', data=data)
plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()

# -------------------------------
# Data Preprocessing
# -------------------------------

# Fill missing values
data['Age'] = data['Age'].fillna(data['Age'].mean())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# Drop unnecessary columns
data = data.drop(columns=['Cabin', 'Name', 'Ticket', 'PassengerId'])

# Convert categorical data to numeric
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})

# Convert Embarked column into numerical columns
data = pd.get_dummies(data, columns=['Embarked'])

# -------------------------------
# Feature Selection
# -------------------------------
X = data.drop(columns=['Survived'])   # Input features
y = data['Survived']                  # Target variable

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Train Machine Learning Model
# -------------------------------
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# -------------------------------
# Make Predictions
# -------------------------------
predictions = model.predict(X_test)

# -------------------------------
# Evaluate Model
# -------------------------------
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")
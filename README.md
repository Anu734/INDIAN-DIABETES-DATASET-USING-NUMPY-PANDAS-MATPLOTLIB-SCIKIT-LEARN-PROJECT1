# INDIAN-DIABETES-DATASET-USING-NUMPY-PANDAS-MATPLOTLIB-SCIKIT-LEARN-PROJECT1
# 1. Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# 2. Load Dataset (Pima Indians Diabetes dataset from UCI)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigree","Age","Outcome"]
df = pd.read_csv(url, names=columns)
print("First 5 rows:\n", df.head())
print("\nDataset Shape:", df.shape)
# 3. Data Exploration
print("\nNull values:\n", df.isnull().sum())
print("\nBasic Stats:\n", df.describe())
# Visualize class distribution
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Distribution")
plt.show()
# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# 4. Split Data
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 5. Build & Train Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
# 6. Evaluation
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Diabetes","Diabetes"], yticklabels=["No Diabetes","Diabetes"])
plt.title("Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.show()

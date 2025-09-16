# Decision Tree Classifier on Titanic dataset

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Inspect first few rows
print("First 5 rows of dataset:")
print(df.head())

# ---------------------- Data Cleaning ----------------------
# Drop irrelevant columns
df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

# Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Convert categorical to numerical
df = pd.get_dummies(df, drop_first=True)

print("\nDataset after cleaning & encoding:")
print(df.head())

# ---------------------- Split ----------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------- Model ----------------------
clf = DecisionTreeClassifier(max_depth=4, random_state=42)
clf.fit(X_train, y_train)

# ---------------------- Evaluation ----------------------
y_pred = clf.predict(X_test)
print("\nDecision Tree Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------------------- Visualization ----------------------
plt.figure(figsize=(15,8))
plot_tree(clf, feature_names=X.columns, class_names=["Not Survived","Survived"], filled=True, fontsize=8)
plt.show()

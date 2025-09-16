import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"  # Public dataset mirror
df = pd.read_csv(url)

print("\nFirst 5 rows of dataset:")
print(df.head())

# -----------------------------
# 2. Data Cleaning
# -----------------------------
print("\nChecking missing values:")
print(df.isnull().sum())

# No missing values in this dataset. If there were:
# df = df.dropna() or df.fillna()

# -----------------------------
# 3. Exploratory Data Analysis
# -----------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# We'll predict MEDV (house price)
X = df.drop(["medv"], axis=1)
y = df["medv"]

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 5. Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 6. Predictions & Evaluation
# -----------------------------
y_pred = model.predict(X_test)

print("\nModel Performance:")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R^2 Score: {r2_score(y_test, y_pred):.2f}")

# -----------------------------
# 7. Visualization
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.7, color="blue")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
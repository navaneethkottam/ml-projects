import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
url = "https://raw.githubusercontent.com/krishnaik06/Polynomial-Linear-Regression/master/Position_Salaries.csv"
df = pd.read_csv(url)

print("\nFirst 5 rows of dataset:")
print(df.head())

# -----------------------------
# 2. Data Cleaning
# -----------------------------
print("\nChecking missing values:")
print(df.isnull().sum())

# Rename columns if needed (to lowercase)
df.columns = [c.lower() for c in df.columns]

# -----------------------------
# 3. Define Features & Target
# -----------------------------
X = df[["level"]]   # Independent variable
y = df["salary"]    # Dependent variable

# -----------------------------
# 4. Linear Regression (Baseline)
# -----------------------------
lin_reg = LinearRegression()
lin_reg.fit(X, y)

# -----------------------------
# 5. Polynomial Regression
# -----------------------------
poly = PolynomialFeatures(degree=4)   # Try degree=2,3,4,...
X_poly = poly.fit_transform(X)

poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)

# -----------------------------
# 6. Predictions & Evaluation
# -----------------------------
y_pred_lin = lin_reg.predict(X)
y_pred_poly = poly_reg.predict(X_poly)

print("\nModel Performance:")
print(f"Linear R^2 Score: {r2_score(y, y_pred_lin):.2f}")
print(f"Polynomial R^2 Score: {r2_score(y, y_pred_poly):.2f}")

# -----------------------------
# 7. Visualization
# -----------------------------
plt.figure(figsize=(10,6))
plt.scatter(X, y, color='red', label='Actual Data')

# Linear regression line
plt.plot(X, y_pred_lin, color='blue', label='Linear Regression')

# Polynomial regression curve
X_grid = np.arange(min(X.level), max(X.level), 0.1).reshape(-1, 1)
plt.plot(X_grid, poly_reg.predict(poly.transform(X_grid)), color='green', label='Polynomial Regression (deg=4)')

plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.title('Polynomial Regression vs Linear Regression')
plt.legend()
plt.show()
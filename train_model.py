import pickle
from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
import numpy as np

# Generate sample data for training
X, y = make_regression(n_samples=100, n_features=5, noise=10, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Save the model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("testing model training...")
print("Model trained and saved as model.pkl")

print("Model trained and saved as model.pkl")
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_}")

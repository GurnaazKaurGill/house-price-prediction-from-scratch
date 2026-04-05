import numpy as np
import pandas as pd

from preprocess import preprocess_data, split_features_target, convert_to_numpy, train_test_split
from model import initialize_parameters, compute_cost, gradient_descent, compute_rmse


# 1. Load data
df = pd.read_csv("data/housing.csv")

# 2. Preprocess
df = preprocess_data(df)

# 3. Split features and target
X, y = split_features_target(df)

# 4. Convert to NumPy
X, y = convert_to_numpy(X, y)

# 5. Train-test split (DO THIS BEFORE SCALING)
X_train, X_test, y_train, y_test = train_test_split(X, y)

# 6. Feature scaling (fit on train, apply to both)
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# 7. Initialize parameters
n_features = X_train.shape[1]
w, b = initialize_parameters(n_features)

# 8. Train model
alpha = 0.001
iterations = 2000

w, b = gradient_descent(X_train, y_train, w, b, alpha, iterations)

# 9. Evaluate model
rmse = compute_rmse(X_test, y_test, w, b)
print("RMSE:", rmse)

test_cost = compute_cost(X_test, y_test, w, b)
print("Final Test Cost:", test_cost)
import pandas as pd
import numpy as np

def handle_missing_values(data):
    """
    Fill missing values in total_bedrooms using median
    """
    median_value = data['total_bedrooms'].median()
    data['total_bedrooms'] = data['total_bedrooms'].fillna(median_value)
    return data


def encode_categorical(data):
    """
    Convert categorical column into numeric using one-hot encoding
    """
    data = pd.get_dummies(data, columns=['ocean_proximity'], dtype=float)
    return data


def preprocess_data(data):
    """
    Full preprocessing pipeline
    """
    data = handle_missing_values(data)
    data = encode_categorical(data)
    return data


def feature_scaling(X):
    """
    Apply standardization
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    # Avoid division by zero
    std[std == 0] = 1

    X_scaled = (X - mean) / std

    return X_scaled


def split_features_target(data):
    """
    Splits dataset into X (features) and y (target)
    """
    X = data.drop('median_house_value', axis=1)
    y = data['median_house_value']
    
    return X, y


def convert_to_numpy(X, y):
    """
    Convert pandas DataFrame/Series to NumPy arrays
    """
    return X.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.float64)


def train_test_split(X, y, test_size=0.2):
    """
    Splits data into train and test sets
    """
    m = X.shape[0]
    
    indices = np.arange(m)
    np.random.shuffle(indices)

    # Split point
    split_index = int(m * (1 - test_size))

    train_idx = indices[:split_index]
    test_idx = indices[split_index:]

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = pd.read_csv("data/housing.csv")

    df = preprocess_data(df)
    print("After preprocessing:")
    print(df.head())
    print("\nShape after preprocessing:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())

    X, y = split_features_target(df)
    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    X, y = convert_to_numpy(X, y)
    print("Type of X:", type(X))
    print("Type of y:", type(y))

    X_train, X_test, y_train, y_test = train_test_split(X, y)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
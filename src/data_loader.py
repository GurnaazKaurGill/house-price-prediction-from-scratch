import pandas as pd

def load_data(path):
    data = pd.read_csv(path)
    return data


def explore_data(data):
    print("----- INFO -----")
    print(data.info())

    print("\n----- DESCRIPTION -----")
    print(data.describe())

    print("\n----- MISSING VALUES -----")
    print(data.isnull().sum())


if __name__ == "__main__":
    data = load_data("data/housing.csv")
    
    explore_data(data)
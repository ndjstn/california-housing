import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_california_housing_df():
    data = fetch_california_housing()
    df = pd.DataFrame(data=data.data, columns=data.feature_names)
    df["MedHouseValue"] = data.target
    return df

import pandas as pd
from config.config import DATA_PATH, TARGET_COLUMN


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def get_features_and_target(df):
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]
    return X, y


def validate_columns(df):
    expected = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount", "Class"]
    for col in expected:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
    return True

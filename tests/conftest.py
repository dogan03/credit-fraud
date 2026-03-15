import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 1000
    data = {f"V{i}": np.random.randn(n) for i in range(1, 29)}
    data["Time"] = np.random.uniform(0, 172800, n)
    data["Amount"] = np.random.exponential(50, n)
    data["Class"] = np.random.choice([0, 1], n, p=[0.998, 0.002])
    return pd.DataFrame(data)


@pytest.fixture
def sample_X_y(sample_df):
    X = sample_df.drop("Class", axis=1)
    y = sample_df["Class"]
    return X, y


@pytest.fixture
def small_X_y():
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(
        np.random.randn(n, 10),
        columns=[f"F{i}" for i in range(10)]
    )
    y = np.array([0] * 190 + [1] * 10)
    return X, y


@pytest.fixture
def trained_model(small_X_y):
    from src.models.model import build_model
    X, y = small_X_y
    model = build_model()
    model.fit(X, y)
    return model

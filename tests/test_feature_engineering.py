import pytest
import numpy as np
import pandas as pd
from src.features.feature_engineering import (
    scale_features,
    get_feature_importance,
    select_top_features,
)


@pytest.fixture
def train_test_data():
    np.random.seed(42)
    X = pd.DataFrame(
        np.random.randn(200, 10),
        columns=[f"F{i}" for i in range(10)]
    )
    split = 160
    return X.iloc[:split], X.iloc[split:]


def test_scale_features_returns_correct_shapes(train_test_data):
    X_train, X_test = train_test_data
    X_train_s, X_test_s = scale_features(X_train, X_test)
    assert X_train_s.shape == X_train.shape
    assert X_test_s.shape == X_test.shape


def test_scale_features_train_mean_near_zero(train_test_data):
    X_train, X_test = train_test_data
    X_train_s, _ = scale_features(X_train, X_test)
    assert np.abs(X_train_s.mean()) < 0.1


def test_get_feature_importance_returns_dict(trained_model, small_X_y):
    X, _ = small_X_y
    importance = get_feature_importance(trained_model, list(X.columns))
    assert isinstance(importance, dict)
    assert len(importance) == X.shape[1]


def test_select_top_features_reduces_features(trained_model, small_X_y):
    X, _ = small_X_y
    result = select_top_features(trained_model, list(X.columns), X.values)
    assert result.shape[1] <= X.shape[1]

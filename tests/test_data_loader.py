import pytest
import pandas as pd
import numpy as np
from src.data.data_loader import (
    load_data,
    get_features_and_target,
    validate_columns,
)


def test_get_features_and_target_returns_correct_shapes(sample_df):
    X, y = get_features_and_target(sample_df)
    assert X.shape[0] == sample_df.shape[0]
    assert len(y) == sample_df.shape[0]


def test_get_features_drops_target_column(sample_df):
    X, y = get_features_and_target(sample_df)
    assert "Class" not in X.columns


def test_target_column_contains_binary_values(sample_df):
    _, y = get_features_and_target(sample_df)
    assert set(y.unique()).issubset({0, 1})


def test_validate_columns_passes_for_valid_df(sample_df):
    assert validate_columns(sample_df) is True


def test_validate_columns_raises_on_missing_column(sample_df):
    df = sample_df.drop(columns=["V1"])
    with pytest.raises(ValueError, match="Missing column"):
        validate_columns(df)


def test_load_data_raises_on_missing_file():
    with pytest.raises(Exception):
        load_data("nonexistent/path.csv")

import pytest
import numpy as np
import pandas as pd
from src.data.data_preprocessor import (
    drop_columns,
    log_transform,
    handle_missing_values,
    drop_high_correlation,
    add_time_features,
    preprocess,
)


def test_drop_columns_removes_time(sample_df):
    result = drop_columns(sample_df.copy())
    assert "Time" not in result.columns


def test_handle_missing_values_fills_nans(sample_df):
    df = sample_df.copy()
    df.loc[0, "Amount"] = np.nan
    result = handle_missing_values(df)
    assert result["Amount"].isnull().sum() == 0


def test_log_transform_makes_amount_positive(sample_df):
    df = sample_df.copy()
    result = log_transform(df)
    assert (result["Amount"] >= 0).all()


def test_add_time_features_creates_sin_cos(sample_df):
    result = add_time_features(sample_df.copy())
    assert "Time_sin" in result.columns
    assert "Time_cos" in result.columns


def test_add_time_features_drops_time_column(sample_df):
    result = add_time_features(sample_df.copy())
    assert "Time" not in result.columns


def test_drop_high_correlation_reduces_columns(sample_df):
    df = sample_df.copy().drop(columns=["Class"])
    df["V1_copy"] = df["V1"]
    result = drop_high_correlation(df)
    assert result.shape[1] < df.shape[1]


def test_preprocess_returns_dataframe(sample_df):
    result = preprocess(sample_df.copy())
    assert isinstance(result, pd.DataFrame)


def test_preprocess_no_missing_values(sample_df):
    result = preprocess(sample_df.copy())
    assert result.isnull().sum().sum() == 0

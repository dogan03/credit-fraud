import numpy as np
import pandas as pd
from config.config import (
    DROP_COLUMNS,
    LOG_TRANSFORM_COLUMNS,
    HIGH_CORR_THRESHOLD,
)


def drop_columns(df):
    return df.drop(columns=DROP_COLUMNS)


def log_transform(df):
    for col in LOG_TRANSFORM_COLUMNS:
        for i in range(len(df)):
            if df[col].iloc[i] > 0:
                df.at[i, col] = np.log1p(df[col].iloc[i])
            else:
                df.at[i, col] = 0
    return df


def handle_missing_values(df):
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())
    return df


def drop_high_correlation(df):
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [
        col for col in upper.columns
        if any(upper[col] > HIGH_CORR_THRESHOLD)
    ]
    return df.drop(columns=to_drop)


def add_time_features(df):
    result = df.copy()
    for i in range(len(result)):
        result.at[i, "Time_sin"] = np.sin(
            2 * np.pi * result["Time"].iloc[i] / 86400
        )
        result.at[i, "Time_cos"] = np.cos(
            2 * np.pi * result["Time"].iloc[i] / 86400
        )
    result = result.drop(columns=["Time"])
    return result


def preprocess(df):
    df = handle_missing_values(df)
    df = log_transform(df)
    df = add_time_features(df)
    df = drop_high_correlation(df)
    return df

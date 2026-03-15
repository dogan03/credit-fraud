import pytest
import numpy as np
import pandas as pd
from src.models.pipeline import apply_smote


def test_smote_increases_minority_class(small_X_y):
    X, y = small_X_y
    X_res, y_res = apply_smote(X, y)
    original_fraud = sum(y == 1)
    new_fraud = sum(y_res == 1)
    assert new_fraud > original_fraud


def test_smote_output_shapes_match(small_X_y):
    X, y = small_X_y
    X_res, y_res = apply_smote(X, y)
    assert X_res.shape[1] == X.shape[1]
    assert len(X_res) == len(y_res)


def test_smote_returns_numpy_arrays(small_X_y):
    X, y = small_X_y
    X_res, y_res = apply_smote(X, y)
    assert isinstance(X_res, np.ndarray)
    assert isinstance(y_res, np.ndarray)

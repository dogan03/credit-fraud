import pytest
import numpy as np
from src.training.trainer import train


def test_train_returns_model_and_test_data(small_X_y):
    X, y = small_X_y
    model, X_test, y_test = train(X, y)
    assert model is not None
    assert len(X_test) > 0
    assert len(y_test) > 0


def test_train_test_split_size(small_X_y):
    X, y = small_X_y
    _, X_test, _ = train(X, y)
    expected = int(len(X) * 0.2)
    assert abs(len(X_test) - expected) <= 2


def test_trained_model_can_predict(small_X_y):
    X, y = small_X_y
    model, X_test, y_test = train(X, y)
    preds = model.predict(X_test)
    assert len(preds) == len(y_test)

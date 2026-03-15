import pytest
import numpy as np
from xgboost import XGBClassifier
from src.models.model import build_model


def test_build_model_returns_xgb_classifier():
    model = build_model()
    assert isinstance(model, XGBClassifier)


def test_model_has_correct_n_estimators():
    model = build_model()
    assert model.n_estimators == 100


def test_model_has_correct_max_depth():
    model = build_model()
    assert model.max_depth == 3


def test_model_has_correct_learning_rate():
    model = build_model()
    assert model.learning_rate == 0.1


def test_model_fit_predict(small_X_y):
    X, y = small_X_y
    model = build_model()
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})


def test_model_predict_proba_shape(small_X_y):
    X, y = small_X_y
    model = build_model()
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2)

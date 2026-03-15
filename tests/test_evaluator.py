import pytest
import numpy as np
from src.evaluation.evaluator import evaluate, evaluate_threshold


def test_evaluate_returns_dict(trained_model, small_X_y):
    X, y = small_X_y
    result = evaluate(trained_model, X, y)
    assert isinstance(result, dict)


def test_evaluate_contains_all_keys(trained_model, small_X_y):
    X, y = small_X_y
    result = evaluate(trained_model, X, y)
    expected_keys = {
        "accuracy", "roc_auc", "f1_score",
        "precision", "recall", "confusion_matrix"
    }
    assert expected_keys.issubset(result.keys())


def test_evaluate_roc_auc_between_0_and_1(trained_model, small_X_y):
    X, y = small_X_y
    result = evaluate(trained_model, X, y)
    assert 0.0 <= result["roc_auc"] <= 1.0


def test_evaluate_accuracy_between_0_and_1(trained_model, small_X_y):
    X, y = small_X_y
    result = evaluate(trained_model, X, y)
    assert 0.0 <= result["accuracy"] <= 1.0


def test_evaluate_threshold_default(trained_model, small_X_y):
    X, y = small_X_y
    result = evaluate_threshold(trained_model, X, y, threshold=0.5)
    assert isinstance(result, dict)
    assert "f1_score" in result


def test_evaluate_threshold_high_threshold(trained_model, small_X_y):
    X, y = small_X_y
    result = evaluate_threshold(trained_model, X, y, threshold=0.9)
    assert result["precision"] >= 0.0

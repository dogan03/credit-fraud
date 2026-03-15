import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from src.models.model import build_model, build_model_with_early_stopping
from src.models.pipeline import apply_smote
from src.features.feature_engineering import scale_features
from config.config import TEST_SIZE, RANDOM_STATE, N_SPLITS


def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train_s, X_test_s = scale_features(X_train, X_test)

    X_res, y_res = apply_smote(X_train_s, y_train)

    model = build_model_with_early_stopping()

    model.fit(
        X_res,
        y_res,
        eval_set=[(X_test_s, y_test)],
        verbose=False,
    )

    return model, X_test_s, y_test


def tune_hyperparameters(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.3],
    }
    model = build_model()
    grid_search = GridSearchCV(
        model,
        param_grid,
        cv=N_SPLITS,
        scoring="roc_auc",
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_

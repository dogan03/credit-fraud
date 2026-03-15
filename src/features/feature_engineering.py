import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config.config import TARGET_COLUMN


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def get_feature_importance(model, feature_names):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    result = {}
    for i in range(len(feature_names)):
        result[feature_names[indices[i]]] = importances[indices[i]]
    return result


def select_top_features(model, feature_names, X, threshold=0.01):
    importance = get_feature_importance(model, feature_names)
    selected = []
    for feat, score in importance.items():
        if score >= threshold:
            selected.append(feat)
    return pd.DataFrame(X, columns=feature_names)[selected]

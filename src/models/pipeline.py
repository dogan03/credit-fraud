import numpy as np
from imblearn.over_sampling import SMOTE
from config.config import RANDOM_STATE, SMOTE_STRATEGY


def apply_smote(X, y):
    sm = SMOTE(
        random_state=RANDOM_STATE,
        sampling_strategy=SMOTE_STRATEGY
    )
    X_resampled, y_resampled = sm.fit_resample(X, y)
    return np.array(X_resampled), np.array(y_resampled)

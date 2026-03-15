from xgboost import XGBClassifier
from config.config import (
    N_ESTIMATORS,
    MAX_DEPTH,
    LEARNING_RATE,
    SCALE_POS_WEIGHT,
    SUBSAMPLE,
    COLSAMPLE_BYTREE,
    MIN_CHILD_WEIGHT,
    RANDOM_STATE,
)


def build_model():
    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        scale_pos_weight=SCALE_POS_WEIGHT,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        min_child_weight=MIN_CHILD_WEIGHT,
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    return model


def build_model_with_early_stopping():
    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        scale_pos_weight=SCALE_POS_WEIGHT,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        min_child_weight=MIN_CHILD_WEIGHT,
        tree_method="hist",
        early_stopping_rounds=10,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
    )
    return model

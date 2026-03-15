import pickle
from config.config import MODEL_SAVE_PATH


def save_model(model, path=MODEL_SAVE_PATH):
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path=MODEL_SAVE_PATH):
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model

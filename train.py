from src.data.data_loader import load_data, get_features_and_target, validate_columns
from src.data.data_preprocessor import preprocess
from src.training.trainer import train
from src.evaluation.evaluator import evaluate
from src.utils.io import save_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    logger.info("Loading data...")
    df = load_data()
    validate_columns(df)

    logger.info("Preprocessing...")
    df = preprocess(df)

    logger.info("Splitting features and target...")
    X, y = get_features_and_target(df)

    logger.info("Training...")
    model, X_test, y_test = train(X, y)

    logger.info("Evaluating...")
    evaluate(model, X_test, y_test)

    logger.info("Saving model...")
    save_model(model)


if __name__ == "__main__":
    main()

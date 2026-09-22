import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import logging
import warnings
import utils

warnings.filterwarnings('ignore', category=FutureWarning)
logger = logging.getLogger(__name__)

def load_features(features_file):
    """
    Load extracted features from a CSV file.
    :param features_file: Path to the CSV file containing extracted features.
    :return: DataFrame with features.
    """
    df = pd.read_csv(features_file)
    if df.empty:
        raise ValueError("The input CSV file is empty.")
    return df

def generate_random_features(model):
    """
    Generate a dictionary or list of random features compatible with the model.
    :param model: Trained RandomForestClassifier model.
    :return: Numpy array or dictionary representing random features.
    """
    if hasattr(model, 'feature_names_in_'):
        # Generate random values matching the feature names
        return {name: float(np.random.rand()) for name in model.feature_names_in_}
    else:
        # Fallback to generating a random array
        n_features = getattr(model, 'n_features_in_', 8)
        return np.random.rand(n_features)

def train_model(features_df):
    """
    Train a classification model on the provided features.
    :param features_df: DataFrame containing features and sound type labels.
    :return: Trained model.
    """
    if 'sound_type' not in features_df.columns:
        raise ValueError("The 'sound_type' column is missing from the features DataFrame.")

    # X should drop 'file' and 'sound_type'
    cols_to_drop = [c for c in ['file', 'sound_type'] if c in features_df.columns]
    X = features_df.drop(columns=cols_to_drop)
    y = features_df['sound_type']

    if X.empty:
        raise ValueError("No feature columns available for training after dropping 'file' and 'sound_type'.")

    # Validate that X has at least one non-constant column with variation
    if (X.nunique() <= 1).all():
        raise ValueError("All feature columns are constant or empty; model cannot be trained.")

    class_counts = y.value_counts()
    min_class_count = class_counts.min()

    # If dataset has fewer than 5 samples or any class has only 1 sample, train on all data without splitting
    if len(features_df) < 5 or min_class_count < 2:
        logger.warning("Dataset is too small or contains single-sample classes. Training on all data without validation split.")
        X_train, y_train = X, y
        X_test, y_test = X, y
    else:
        # Stratify can be used safely since every class has at least 2 samples
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    logger.info(f"Model Training Accuracy: {score}")
    print(f"Model Training Accuracy: {score}")

    return model

if __name__ == "__main__":
    utils.setup_logging()
    features_file = utils.FEATURES_CSV
    try:
        features_df = load_features(features_file)
        model = train_model(features_df)
        joblib.dump(model, utils.MODEL_PATH)
        logger.info(f"Model saved successfully to {utils.MODEL_PATH}")
    except Exception as e:
        logger.error(f"Error in model training pipeline: {e}")

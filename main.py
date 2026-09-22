import os
import joblib
import data_preparation
import feature_extraction
import model_training
import sound_generation
import utils
import logging

logger = logging.getLogger(__name__)

def main():
    utils.setup_logging()
    logger.info("Starting AudioGen pipeline execution.")

    # Step 1: Data Preparation
    data_preparation.process()

    # Step 2: Feature Extraction
    features_df = feature_extraction.process_folder('tagged_sounds')
    if not features_df.empty:
        features_df.to_csv(utils.FEATURES_CSV, index=False)
        logger.info(f"Features extracted dynamically and saved to {utils.FEATURES_CSV}.")
    else:
        logger.warning(f"No features extracted from 'tagged_sounds'. Checking for existing {utils.FEATURES_CSV}...")

    # Step 3: Model Training
    if not os.path.exists(utils.FEATURES_CSV):
        logger.error(f"Error: Feature CSV file '{utils.FEATURES_CSV}' not found. Cannot proceed to model training.")
        return

    logger.info("Loading features and starting model training...")
    try:
        features_df = model_training.load_features(utils.FEATURES_CSV)
        model = model_training.train_model(features_df)
        joblib.dump(model, utils.MODEL_PATH)
        logger.info(f"Model trained and saved to {utils.MODEL_PATH}.")
    except Exception as e:
        logger.error(f"Error during model training: {e}")
        return

    # Step 4: Sound Generation
    logger.info("Generating sample sound...")
    try:
        model = joblib.load(utils.MODEL_PATH)
        input_features = model_training.generate_random_features(model)
        sound_generation.generate_and_save_sound(model, input_features, 'generated_sound.wav')
        logger.info("Sample sound 'generated_sound.wav' synthesized successfully.")
    except Exception as e:
        logger.error(f"Error during sound generation: {e}")

    logger.info("AudioGen pipeline execution finished.")

if __name__ == "__main__":
    main()

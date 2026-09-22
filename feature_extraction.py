import os
import logging
import numpy as np
import librosa
import pandas as pd
import utils

logger = logging.getLogger(__name__)

def extract_features(file_path):
    """
    Extract audio features from a file.
    :param file_path: Path to the audio file.
    :return: Dictionary of extracted features or None on error.
    """
    try:
        # Load audio with librosa
        y, sr = librosa.load(file_path, sr=None)
        
        # Calculate features and handle empty signal edge case
        if len(y) == 0:
            logger.warning(f"Audio file is empty: {file_path}")
            return None
            
        features = {
            'chroma_stft': np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
            'rmse': np.mean(librosa.feature.rms(y=y)),
            'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
            'spectral_bandwidth': np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
            'rolloff': np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
            'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)),
            'harmony': np.mean(librosa.effects.harmonic(y)),
            'perceptr_mean': np.mean(librosa.effects.percussive(y))
        }
        return features
    except Exception as e:
        logger.error(f"Error loading or extracting features from {file_path}: {e}")
        return None

def process_folder(folder_path):
    """
    Process subfolders inside folder_path, extracting features from WAV files.
    :param folder_path: Root folder path containing subfolders.
    :return: pandas DataFrame of features.
    """
    features_list = []
    if not os.path.exists(folder_path):
        logger.warning(f"Folder '{folder_path}' does not exist.")
        return pd.DataFrame()

    for subdir, dirs, files in os.walk(folder_path):
        # Skip files directly under the root folder path (which would be assigned the root name as sound_type)
        if os.path.abspath(subdir) == os.path.abspath(folder_path):
            continue
            
        sound_type = os.path.basename(subdir)
        for file in files:
            if file.lower().endswith('.wav') and not file.startswith('.'):
                file_path = os.path.join(subdir, file)
                features = extract_features(file_path)
                if features is not None:
                    features['file'] = file
                    features['sound_type'] = sound_type  # Add sound type label
                    features_list.append(features)
                    logger.info(f"Successfully processed {file_path}")

    return pd.DataFrame(features_list)

if __name__ == "__main__":
    utils.setup_logging()
    input_folder = 'tagged_sounds'
    features_df = process_folder(input_folder)
    if not features_df.empty:
        features_df.to_csv(utils.FEATURES_CSV, index=False)
        logger.info(f"Saved features to {utils.FEATURES_CSV}")
    else:
        logger.warning("No features extracted.")


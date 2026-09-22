import numpy as np
import joblib
import soundfile as sf
import logging
import utils

logger = logging.getLogger(__name__)

def load_model(model_file):
    """
    Load the trained model from a file.
    :param model_file: Path to the model file.
    :return: Loaded model.
    """
    return joblib.load(model_file)

def generate_sound_features(model, input_features):
    """
    Predict the sound class (e.g. 'bass_drum') from input features.
    :param model: Trained model.
    :param input_features: Input features dict or list to base the generation on.
    :return: Predicted sound type label string.
    """
    import pandas as pd
    if isinstance(input_features, dict):
        df = pd.DataFrame([input_features])
        if hasattr(model, 'feature_names_in_'):
            df = df.reindex(columns=model.feature_names_in_, fill_value=0.0)
        return model.predict(df)[0]
    elif hasattr(model, 'feature_names_in_'):
        # If it's a 1D or 2D array-like structure, wrap it into a DataFrame with correct columns
        arr = np.array(input_features)
        if arr.ndim == 1:
            df = pd.DataFrame([arr], columns=model.feature_names_in_)
        else:
            df = pd.DataFrame(arr, columns=model.feature_names_in_)
        return model.predict(df)[0]
    else:
        arr = np.array(input_features)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return model.predict(arr)[0]

def synthesize_sound(sound_type, samplerate=22050):
    """
    Synthesize a sound based on its type using preset parameters.
    :param sound_type: String representation of the sound type.
    :param samplerate: Audio sample rate.
    :return: Synthesized sound as a numpy array.
    """
    if not isinstance(sound_type, str):
        sound_type = str(sound_type)

    t_max = 0.5  # Default duration in seconds
    t = np.linspace(0, t_max, int(samplerate * t_max), endpoint=False)

    if sound_type == "bass_drum":
        # Bass drum: Exponential sweep from 150Hz down to 40Hz, fast exponential decay
        f_sweep = np.exp(np.linspace(np.log(150), np.log(40), len(t)))
        sound = np.sin(2 * np.pi * f_sweep * t)
        envelope = np.exp(-12 * t)
        return sound * envelope

    elif sound_type == "snare_drum":
        # Snare: White noise + short 180Hz sine tone, medium decay
        noise = np.random.normal(0, 0.4, len(t))
        tone = np.sin(2 * np.pi * 180 * t)
        envelope = np.exp(-15 * t)
        return (noise * 0.75 + tone * 0.25) * envelope

    elif sound_type == "hi_hat":
        # Hi-hat: Very short noise burst
        noise = np.random.normal(0, 0.5, len(t))
        envelope = np.exp(-60 * t)
        return noise * envelope

    elif sound_type == "open_hat":
        # Open-hat: Moderate noise decay
        noise = np.random.normal(0, 0.5, len(t))
        envelope = np.exp(-15 * t)
        return noise * envelope

    elif sound_type == "crash":
        # Crash: Long noisy decay
        t_crash = np.linspace(0, 1.5, int(samplerate * 1.5), endpoint=False)
        noise = np.random.normal(0, 0.5, len(t_crash))
        envelope = np.exp(-3 * t_crash)
        return noise * envelope

    elif sound_type == "ride":
        # Ride: Metallic tone + noise
        t_ride = np.linspace(0, 1.2, int(samplerate * 1.2), endpoint=False)
        tone = 0.6 * np.sin(2 * np.pi * 580 * t_ride) + 0.4 * np.sin(2 * np.pi * 810 * t_ride)
        noise = np.random.normal(0, 0.15, len(t_ride))
        envelope = np.exp(-4 * t_ride)
        return (tone + noise) * envelope

    elif sound_type == "clap":
        # Handclap: 3 short impulses followed by decay
        sound = np.zeros(len(t))
        spacing = int(0.012 * samplerate)  # 12ms space
        for i in range(3):
            start = i * spacing
            length = len(t) - start
            if length > 0:
                impulse_t = t[:length]
                sound[start:] += np.random.normal(0, 0.4, length) * np.exp(-80 * impulse_t)
        # Main body decay
        sound += np.random.normal(0, 0.3, len(t)) * np.exp(-15 * t)
        return np.clip(sound, -1.0, 1.0)

    elif sound_type == "rim_shot":
        # Rim shot: high pitch chirp, extremely fast decay
        envelope = np.exp(-100 * t)
        f_sweep = np.linspace(800, 300, len(t))
        return np.sin(2 * np.pi * f_sweep * t) * envelope

    elif sound_type == "high_tom":
        f_sweep = np.linspace(220, 110, len(t))
        return np.sin(2 * np.pi * f_sweep * t) * np.exp(-10 * t)

    elif sound_type == "mid_tom":
        f_sweep = np.linspace(160, 80, len(t))
        return np.sin(2 * np.pi * f_sweep * t) * np.exp(-10 * t)

    elif sound_type == "low_tom":
        f_sweep = np.linspace(110, 55, len(t))
        return np.sin(2 * np.pi * f_sweep * t) * np.exp(-10 * t)

    else:
        # Fallback: simple sweep
        f_sweep = np.linspace(440, 220, len(t))
        return np.sin(2 * np.pi * f_sweep * t) * np.exp(-6 * t)

def generate_and_save_sound(model, input_features, output_file, samplerate=22050):
    """
    Generate, synthesize, and save a sound to output_file based on model predictions.
    :param model: Trained model.
    :param input_features: Input feature list or dictionary.
    :param output_file: Destination file path.
    :param samplerate: Sampling rate.
    """
    predicted_type = generate_sound_features(model, input_features)
    logger.info(f"Features predicted as class: '{predicted_type}'")
    sound = synthesize_sound(predicted_type, samplerate)
    sf.write(output_file, sound, samplerate)
    logger.info(f"Synthesized waveform saved to {output_file}")

if __name__ == "__main__":
    utils.setup_logging()
    try:
        model = load_model(utils.MODEL_PATH)
        # Generate random input features compatible with model
        if hasattr(model, 'feature_names_in_'):
            input_features = {name: float(np.random.rand()) for name in model.feature_names_in_}
        else:
            n_feats = getattr(model, 'n_features_in_', 8)
            input_features = np.random.rand(n_feats)

        predicted_type = generate_sound_features(model, input_features)
        logger.info(f"Features predicted as class: '{predicted_type}'")
        
        samplerate = 22050
        sound = synthesize_sound(predicted_type, samplerate)
        
        # Save the generated sound to a file
        sf.write('generated_sound.wav', sound, samplerate)
        logger.info("Saved 'generated_sound.wav'")

        # Optional: Save a spectrogram of the generated sound in a headless environment
        try:
            import matplotlib
            matplotlib.use('Agg')  # Force non-interactive backend
            import matplotlib.pyplot as plt
            from scipy.signal import spectrogram
            
            f, t, Sxx = spectrogram(sound, samplerate)
            
            plt.figure(figsize=(8, 5))
            plt.pcolormesh(t, f, Sxx, shading='gouraud')
            plt.ylabel('Frequency [Hz]')
            plt.xlabel('Time [sec]')
            plt.title(f"Spectrogram of Synthesized '{predicted_type}'")
            plt.colorbar(label='Intensity')
            plt.tight_layout()
            plt.savefig('spectrogram.png')
            plt.close()
            logger.info("Spectrogram saved as 'spectrogram.png'")
        except Exception as plot_err:
            logger.warning(f"Failed to generate spectrogram plot: {plot_err}")

        logger.info("Successfully ran standalone sound generation script.")
    except Exception as e:
        logger.error(f"Error running standalone generation: {e}")

# 🎵 AudioGen: AI-Powered Sound Generation & Classification 🎶

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://opensource.org/licenses/MIT)
[![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen)](CONTRIBUTING.md)

## 🌟 Overview

**AudioGen** is a powerful and versatile tool that leverages AI and machine learning to generate, classify, and analyze audio.  Whether you're a musician looking for unique soundscapes, a sound engineer needing efficient audio classification, or a developer wanting to integrate audio intelligence into your applications, AudioGen provides an intuitive and customizable platform to bring your sonic visions to life.  Imagine creating custom sound effects for a video game, automatically tagging audio files in a large library, or even generating entirely new musical compositions – AudioGen makes it possible.

## ✨ Key Features

*   🎤 **Sound Generation:**  Generate diverse and original sounds using pre-trained models or your own custom-trained models. Create everything from realistic ambient noises to synthesized instrument sounds, all from Python or a command-line interface.
*   🎚️ **Audio Classification:** Automatically categorize audio files into predefined sound types (e.g., "speech," "music," "nature sounds").  Leverage pre-trained models for immediate use or train your own classifiers for specialized sound recognition tasks.
*   🧠 **Custom Model Training:**  Train your own sound classification models using extracted audio features and your own datasets.  Fine-tune models to achieve optimal accuracy for your specific audio needs.
*   📊 **Advanced Feature Extraction:**  Extract a wide range of audio features (e.g., Chroma STFT, Root Mean Square Energy (RMSE), Spectral Centroid, MFCCs) to gain deeper insights into your audio data.
*   📂 **Data Preparation Tools:**  Organize, tag, and prepare audio datasets for efficient model training and evaluation.  Utilities for splitting audio files, converting formats, and creating balanced datasets.
*   🔧 **Customizable Pipelines:** Tailor every step of the audio processing workflow, from feature extraction parameters to model architectures. Experiment with different configurations to optimize performance and create truly unique audio experiences.
*   🔌 **Seamless Integration:**  Easily integrate AudioGen's capabilities into your existing Python applications, web services, or audio processing pipelines.

## 🛠️ Installation

1.  **Clone the Repository:**

    ```bash
    git clone https://github.com/fabriziosalmi/audiogen.git
    cd audiogen
    ```

2.  **Create a Virtual Environment (Recommended):**

    ```bash
    python3 -m venv venv
    source venv/bin/activate  # or venv\Scripts\activate on Windows
    ```

3.  **Install Dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Usage

### 🔊 Generate Sounds

#### Command Line Interface (CLI)

Generate a specific sound type directly (e.g. `bass_drum`, `snare_drum`, `hi_hat`, `clap`, `open_hat`, `crash`, `ride`, `rim_shot`, `low_tom`, `mid_tom`, `high_tom`):

```bash
python generate_sound_cli.py bass_drum --output synthesized_bass.wav
```

Or classify an existing audio file using the trained model and generate a matching synthesized hit:

```bash
python generate_sound_cli.py --input_audio path/to/sample.wav --output matching_synth.wav
```

Check the CLI help for all options:
```bash
python generate_sound_cli.py --help
```

#### Python Script

Integrate sound generation and classification directly into your Python code:

```python
import joblib
from sound_generation import synthesize_sound, generate_sound_features
import utils

# Load the trained RandomForestClassifier model
model = joblib.load(utils.MODEL_PATH)

# Synthesize a sound directly from a class type
sound = synthesize_sound('bass_drum', samplerate=22050)

# Or predict a class type from feature values and synthesize the match
test_features = {
    'chroma_stft': 0.77,
    'rmse': 0.20,
    'spectral_centroid': 1600.0,
    'spectral_bandwidth': 2800.0,
    'rolloff': 3500.0,
    'zero_crossing_rate': 0.01,
    'harmony': 0.0,
    'perceptr_mean': 0.0
}
predicted_class = generate_sound_features(model, test_features)
matched_sound = synthesize_sound(predicted_class, samplerate=22050)
```

### 🏋️‍♂️ Train a Model

1. **Prepare Your Audio Data:** Place raw audio files in the `input_sounds` folder. The naming convention of the files should contain matching criteria defined in `sound_tags.json` (e.g. `bd` for bass drum, `sd` for snare drum, `hh` for hi-hat).

2. **Run the Pipeline:**
   To run the entire pipeline (tagging, feature extraction, training, and sample generation) in one step:
   ```bash
   python main.py
   ```

3. **Or run steps individually:**
   * **Extract Features:**
     ```python
     from feature_extraction import process_folder
     import utils

     features_df = process_folder('tagged_sounds')
     features_df.to_csv(utils.FEATURES_CSV, index=False)
     ```
   * **Train the Model:**
     ```python
     from model_training import load_features, train_model
     import joblib
     import utils

     features_df = load_features(utils.FEATURES_CSV)
     model = train_model(features_df)
     joblib.dump(model, utils.MODEL_PATH)
     ```

### 📂 Data Preparation & Tagging

Organize and label raw audio files by running:
```python
from data_preparation import process

process()
```
This scans `input_sounds/` for valid audio formats, filters out system files, matches them against `sound_tags.json`, and exports categorized WAV outputs to subdirectories inside `tagged_sounds/`.

---

## 🤝 Contributing

We welcome contributions of all kinds! Please see our [contributing guidelines](CONTRIBUTING.md) for details on how to get involved. Areas for contribution include:

* Adding new sound synthesis shapes
* Tuning classifier parameters
* Developing new audio features
* Improving documentation
* Fixing bugs

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

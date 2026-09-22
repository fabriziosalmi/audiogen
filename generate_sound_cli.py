import argparse
import os
import joblib
import numpy as np
import soundfile as sf
import sound_generation
import feature_extraction
import utils
import logging

logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Generate specific types of sounds using trained models or direct synthesis")
    parser.add_argument('sound_type_pos', nargs='?', type=str, help='Type of sound to generate (e.g. bass_drum, snare_drum, hi_hat)')
    parser.add_argument('--sound_type', type=str, help='Type of sound to generate (flag version)')
    parser.add_argument('--input_audio', type=str, help='Input audio file to classify and synthesize')
    parser.add_argument('--output', type=str, default='generated_sound.wav', help='Output sound file (WAV)')
    parser.add_argument('--samplerate', type=int, default=22050, help='Sample rate for the generated audio')
    
    args = parser.parse_args()
    utils.setup_logging()

    target_sound_type = args.sound_type or args.sound_type_pos

    if not target_sound_type and not args.input_audio:
        parser.print_help()
        return

    if target_sound_type:
        sound_type = target_sound_type.lower()
        logger.info(f"Generating sound of type '{sound_type}' directly...")
        try:
            sound = sound_generation.synthesize_sound(sound_type, args.samplerate)
            sf.write(args.output, sound, args.samplerate)
            print(f"Successfully generated '{sound_type}' and saved to: {args.output}")
        except Exception as e:
            logger.error(f"Error synthesizing sound: {e}")
            print(f"Error synthesizing sound: {e}")

    elif args.input_audio:
        if not os.path.exists(args.input_audio):
            print(f"Error: Input audio file '{args.input_audio}' does not exist.")
            return

        if not os.path.exists(utils.MODEL_PATH):
            print(f"Error: Trained model file '{utils.MODEL_PATH}' not found. Please train the model first by running main.py.")
            return

        logger.info(f"Loading classifier model from {utils.MODEL_PATH}...")
        try:
            model = joblib.load(utils.MODEL_PATH)
            logger.info(f"Extracting features from input file {args.input_audio}...")
            features = feature_extraction.extract_features(args.input_audio)
            
            if features is None:
                print("Error: Could not extract features from input audio.")
                return

            predicted_type = sound_generation.generate_sound_features(model, features)
            print(f"Input audio classified as: '{predicted_type}'")
            logger.info(f"Classified as '{predicted_type}'. Synthesizing matching waveform...")

            sound = sound_generation.synthesize_sound(predicted_type, args.samplerate)
            sf.write(args.output, sound, args.samplerate)
            print(f"Successfully generated matching '{predicted_type}' sound and saved to: {args.output}")
        except Exception as e:
            logger.error(f"Error classifying and synthesizing sound: {e}")
            print(f"Error: {e}")

if __name__ == '__main__':
    main()


import os
import json
import logging
from pydub import AudioSegment
import utils

logger = logging.getLogger(__name__)

def load_tags(tags_file):
    """
    Load tags from a JSON file.
    :param tags_file: Path to the JSON file containing tags.
    :return: Dictionary of tags.
    """
    with open(tags_file, 'r') as file:
        tags = json.load(file)
    return tags

def tag_sounds(input_folder, output_folder, tags):
    """
    Organize and tag sound files.
    :param input_folder: Folder containing input sound files.
    :param output_folder: Folder where tagged sound files will be saved.
    :param tags: Dictionary of tags for categorizing sounds.
    """
    if not os.path.exists(input_folder):
        logger.warning(f"Input directory '{input_folder}' does not exist.")
        return

    supported_extensions = ('.wav', '.mp3', '.ogg', '.aif', '.aiff', '.flac', '.m4a')
    
    for sound_file in os.listdir(input_folder):
        sound_path = os.path.join(input_folder, sound_file)
        
        # Skip subdirectories and hidden files
        if not os.path.isfile(sound_path) or sound_file.startswith('.'):
            continue
            
        # Skip unsupported files
        if not sound_file.lower().endswith(supported_extensions):
            logger.info(f"Skipping non-audio file: {sound_file}")
            continue

        try:
            sound = AudioSegment.from_file(sound_path)
        except Exception as e:
            logger.error(f"Failed to load audio file {sound_file}: {e}")
            continue
        
        matched = False
        for tag, criteria in tags.items():
            if criteria in sound_file:
                tagged_folder = os.path.join(output_folder, tag)
                if not os.path.exists(tagged_folder):
                    os.makedirs(tagged_folder)
                try:
                    sound.export(os.path.join(tagged_folder, sound_file), format='wav')
                    matched = True
                    logger.info(f"Exported {sound_file} to {tagged_folder}")
                except Exception as e:
                    logger.error(f"Failed to export {sound_file} to {tagged_folder}: {e}")
        
        if not matched:
            logger.warning(f"No matching tag criteria found for file: {sound_file}")

def process():
    """
    Run the data preparation process using default config.
    """
    input_folder = 'input_sounds'
    output_folder = 'tagged_sounds'
    tags_file = utils.TAGS_JSON

    if not os.path.exists(input_folder):
        os.makedirs(input_folder)
        logger.info(f"Created '{input_folder}' directory. Please place audio files there.")
        return

    logger.info("Starting data preparation and tagging...")
    tags = load_tags(tags_file)
    tag_sounds(input_folder, output_folder, tags)
    logger.info("Data preparation completed.")

if __name__ == "__main__":
    utils.setup_logging()
    process()

# accept_xtts_license.py
from TTS.api import TTS

# Use the exact model name you have in your .env file
model_name = "tts_models/multilingual/multi-dataset/xtts_v2"

print(f"Attempting to load (and potentially download) XTTS model: {model_name}")
print("If prompted about the license, please read the terms and type 'y' and press Enter.")

try:
    # Instantiating the TTS object triggers the download and license prompt if needed
    tts = TTS(model_name=model_name, progress_bar=True, gpu=False) # Use gpu=False for this manual step unless you have CUDA configured
    print("\nModel loaded successfully! License should now be accepted/cached.")
    print("Model cache directory likely:", tts.manager.models_dir) # Shows where models are stored
except Exception as e:
    print(f"\nError loading model: {e}")
    print("Please ensure you accepted the license if prompted.")
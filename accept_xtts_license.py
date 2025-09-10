# accept_xtts_license.py
import os
from TTS.api import TTS
from dotenv import load_dotenv

# Load .env to get the model name specified there
load_dotenv()
model_name = os.getenv("COQUI_MODEL_NAME")

# Only proceed if the model is XTTS
if model_name and "xtts" in model_name:
    print(f"Attempting to load/download XTTS model to accept license: {model_name}")
    try:
        # Set environment variable to auto-accept (USE WITH CAUTION - ENSURE YOU AGREE TO CPML)
        # This prevents the interactive prompt during Docker build
        print("Setting COQUI_TOS_AGREED=1 to accept license non-interactively for build.")
        os.environ["COQUI_TOS_AGREED"] = "1"

        # Instantiating the TTS object triggers the download/cache check
        tts = TTS(model_name=model_name, progress_bar=False, gpu=False) # No progress bar in build
        print(f"XTTS Model ({model_name}) check/download complete.")

        # Clean up env variable after use within this script
        if "COQUI_TOS_AGREED" in os.environ:
            del os.environ["COQUI_TOS_AGREED"]

    except Exception as e:
        print(f"\nError during XTTS pre-loading/license acceptance: {e}")
        # Optionally exit to fail the build:
        # import sys
        # sys.exit(1)
else:
    print(f"Skipping XTTS license pre-acceptance (Model '{model_name}' is not XTTS).")

print("License acceptance script finished.")
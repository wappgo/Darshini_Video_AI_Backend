# # services.py (Ensuring absolute paths for subprocess)
# image working

# import os
# import time
# import uuid
# import asyncio
# import logging
# from dotenv import load_dotenv
# import groq
# import torch
# import re
# import subprocess
# import sys

# # --- Configure Logger ---
# logger = logging.getLogger(__name__)
# if not logger.hasHandlers():
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#         datefmt='%Y-%m-%d %H:%M:%S'
#     )

# # --- Load Environment Variables ---
# if not os.getenv("PROJECT_ENV_LOADED"):
#     if load_dotenv():
#         logger.info("services.py: Loaded .env variables.")
#     else:
#         logger.info("services.py: No .env found or python-dotenv not installed. Using existing os.environ.")
#     os.environ["PROJECT_ENV_LOADED"] = "True"

# # --- Module-Level Configuration ---
# OUTPUT_DIR_ENV = os.getenv("OUTPUT_DIR", "./output_local_default/")
# try:
#     os.makedirs(OUTPUT_DIR_ENV, exist_ok=True)
#     OUTPUT_DIR = os.path.abspath(OUTPUT_DIR_ENV)
#     logger.info(f"OUTPUT_DIR configured to: {OUTPUT_DIR}")
# except OSError as e:
#     logger.error(f"CRITICAL: Could not create OUTPUT_DIR '{OUTPUT_DIR_ENV}': {e}. Using current dir.")
#     OUTPUT_DIR = os.path.abspath(".")

# WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "base.en")

# DIFF2LIP_ROOT_DIR_ENV = os.getenv("DIFF2LIP_ROOT_DIR")
# DIFF2LIP_ROOT_DIR = os.path.abspath(DIFF2LIP_ROOT_DIR_ENV) if DIFF2LIP_ROOT_DIR_ENV else None

# LIPSYNC_INFERENCE_SCRIPT_PATH_ENV = os.getenv("DIFF2LIP_INFERENCE_SCRIPT_PATH")
# LIPSYNC_INFERENCE_SCRIPT_PATH = os.path.abspath(LIPSYNC_INFERENCE_SCRIPT_PATH_ENV) if LIPSYNC_INFERENCE_SCRIPT_PATH_ENV else None

# LIPSYNC_CHECKPOINT_PATH_ENV = os.getenv("DIFF2LIP_CHECKPOINT_PATH")
# LIPSYNC_CHECKPOINT_PATH = os.path.abspath(LIPSYNC_CHECKPOINT_PATH_ENV) if LIPSYNC_CHECKPOINT_PATH_ENV else None

# LIPSYNC_CONFIG_PATH_ENV = os.getenv("DIFF2LIP_CONFIG_PATH") # Optional
# LIPSYNC_CONFIG_PATH = os.path.abspath(LIPSYNC_CONFIG_PATH_ENV) if LIPSYNC_CONFIG_PATH_ENV else None

# BASE_AVATAR_PATH_ENV = os.getenv("BASE_AVATAR_STILL_IMAGE_PATH")
# BASE_AVATAR_PATH = os.path.abspath(BASE_AVATAR_PATH_ENV) if BASE_AVATAR_PATH_ENV else None

# LIPSYNC_PYTHON_EXECUTABLE = os.getenv("LIPSYNC_PYTHON_EXECUTABLE", sys.executable)
# DEVICE_FROM_ENV = os.getenv("DEVICE", "cuda")

# ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
# ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "p9aflnsbBe1o0aDeQa97")

# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama3-70b-8192")

# try:
#     from elevenlabs.client import AsyncElevenLabs
#     ELEVENLABS_AVAILABLE = True
#     logger.info("Successfully imported ElevenLabs client.")
# except ImportError:
#     AsyncElevenLabs = None
#     ELEVENLABS_AVAILABLE = False
#     logger.warning("ElevenLabs library not found. TTS will fail.")

# whisper_stt_model = None
# LIPSYNC_COMPONENT_READY = False
# EFFECTIVE_DEVICE = None

# def load_models():
#     global whisper_stt_model, LIPSYNC_COMPONENT_READY, EFFECTIVE_DEVICE
#     logger.info("--- Starting Model and Component Loading ---")

#     if EFFECTIVE_DEVICE is None:
#         if DEVICE_FROM_ENV.lower() == "cuda":
#             if not torch.cuda.is_available():
#                 logger.warning("CUDA specified but torch.cuda.is_available() is False. Falling back to CPU.")
#                 EFFECTIVE_DEVICE = "cpu"
#             else:
#                 logger.info("CUDA is available.")
#                 try:
#                     current_device_idx = torch.cuda.current_device()
#                     logger.info(f"Using CUDA device: {torch.cuda.get_device_name(current_device_idx)} (Index: {current_device_idx})")
#                 except Exception as gpu_err: logger.warning(f"Could not get CUDA device name: {gpu_err}.")
#                 EFFECTIVE_DEVICE = "cuda"
#         else:
#             logger.info(f"Device configured to: {DEVICE_FROM_ENV.upper()} in env. Using CPU.")
#             EFFECTIVE_DEVICE = "cpu"
#         logger.info(f"Effective device for models: {EFFECTIVE_DEVICE.upper()}")

#     if WHISPER_MODEL_NAME:
#         try:
#             import whisper
#             logger.info(f"Loading Whisper STT: {WHISPER_MODEL_NAME} onto {EFFECTIVE_DEVICE}...")
#             whisper_stt_model = whisper.load_model(WHISPER_MODEL_NAME, device=EFFECTIVE_DEVICE)
#             logger.info(f"Whisper STT model '{WHISPER_MODEL_NAME}' loaded.")
#         except Exception as e: logger.error(f"Failed to load Whisper STT: {e}", exc_info=True); whisper_stt_model = None
#     else: logger.error("WHISPER_MODEL_NAME not set.")

#     if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not imported. TTS fails.")
#     elif not ELEVENLABS_API_KEY: logger.warning("ELEVENLABS_API_KEY not found. TTS fails.")
#     else: logger.info("ElevenLabs ready for TTS.")

#     logger.info("--- Checking Diff2Lip Configuration ---")
#     paths_ok = True
#     # Use module-level absolute paths for checks
#     for name, path in [
#         ("Diff2Lip Root Dir", DIFF2LIP_ROOT_DIR), ("Diff2Lip Script", LIPSYNC_INFERENCE_SCRIPT_PATH),
#         ("Diff2Lip Checkpoint", LIPSYNC_CHECKPOINT_PATH), ("Base Avatar", BASE_AVATAR_PATH),
#     ]:
#         if not path: logger.error(f"CRITICAL CONFIG: {name} path is not set or resolved."); paths_ok = False; continue
#         if name == "Diff2Lip Root Dir" and not os.path.isdir(path): logger.error(f"{name} not a valid dir: '{path}'"); paths_ok = False
#         elif name != "Diff2Lip Root Dir" and not os.path.exists(path): logger.error(f"{name} not found: '{path}'"); paths_ok = False
    
#     if LIPSYNC_CONFIG_PATH and not os.path.exists(LIPSYNC_CONFIG_PATH): # LIPSYNC_CONFIG_PATH is already absolute
#         logger.warning(f"Diff2Lip Config Path ('{LIPSYNC_CONFIG_PATH}') set but file not found.")

#     if paths_ok:
#         logger.info("Diff2Lip components appear configured.")
#         LIPSYNC_COMPONENT_READY = True
#         if LIPSYNC_INFERENCE_SCRIPT_PATH and os.path.exists(LIPSYNC_INFERENCE_SCRIPT_PATH) and not os.access(LIPSYNC_INFERENCE_SCRIPT_PATH, os.X_OK) and sys.platform != "win32":
#             logger.warning(f"Diff2Lip script {LIPSYNC_INFERENCE_SCRIPT_PATH} may not be executable. Setting.")
#             try: os.chmod(LIPSYNC_INFERENCE_SCRIPT_PATH, 0o755)
#             except Exception as perm_err: logger.error(f"Failed to set execute permission: {perm_err}")
#     else: logger.error("Critical Diff2Lip paths invalid. Lipsync will fail."); LIPSYNC_COMPONENT_READY = False

#     if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.warning("GROQ_API_KEY not found/empty. LLM fails.")
#     else: logger.info("Groq API Key found.")
#     logger.info("--- load_models() checks complete. ---")

# async def transcribe_audio(audio_path: str) -> tuple[str | None, float | None, int]:
#     start_time = time.time()
#     if not whisper_stt_model: logger.error("Whisper STT model not loaded."); return None, None, 0
#     if not os.path.exists(audio_path): logger.error(f"Audio for STT NOT exist: {audio_path}"); return None, None, int((time.time() - start_time) * 1000)
#     try:
#         logger.info(f"Transcribing: {audio_path} on {EFFECTIVE_DEVICE}")
#         result = await asyncio.to_thread(whisper_stt_model.transcribe, audio_path, fp16=(EFFECTIVE_DEVICE.lower() == 'cuda'))
#         text, confidence, latency = result['text'], None, int((time.time() - start_time) * 1000)
#         logger.info(f"Whisper: '{text[:100]}...' Latency: {latency}ms")
#         return text, confidence, latency
#     except Exception as e: logger.error(f"Whisper STT Error: {e}", exc_info=True); return None, None, int((time.time() - start_time) * 1000)

# async def query_llm(user_text: str, session_id: str | None = None) -> tuple[str | None, int]:
#     start_time = time.time()
#     if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.error("Groq API key not set/empty."); return None, 0
#     if not user_text: logger.warning("No text for LLM."); return None, 0
#     try:
#         logger.info(f"Querying Groq (model: {GROQ_MODEL_NAME}) for: '{user_text[:100]}...'")
#         system_prompt = "आप एक सहायक AI वीडियो असिस्टेंट हैं। केवल हिंदी में देवनागरी लिपि का उपयोग करके उत्तर दें। अपने उत्तर संक्षिप्त और मैत्रीपूर्ण रखें।"
#         messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
#         client = groq.AsyncGroq(api_key=GROQ_API_KEY)
#         response = await client.chat.completions.create(model=GROQ_MODEL_NAME, messages=messages, max_tokens=250)
#         llm_response, latency = response.choices[0].message.content.strip(), int((time.time() - start_time) * 1000)
#         logger.info(f"Groq response: '{llm_response[:100]}...' Latency: {latency}ms")
#         return llm_response, latency
#     except Exception as e: logger.error(f"Groq LLM Error: {e}", exc_info=True); return None, int((time.time() - start_time) * 1000)

# async def generate_speech(text: str) -> tuple[str | None, int]:
#     start_time = time.time()
#     if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not available."); return None, 0
#     if not ELEVENLABS_API_KEY: logger.error("ElevenLabs API Key missing."); return None, 0
#     if not text: logger.warning("No text for TTS."); return None, 0
#     if AsyncElevenLabs is None: logger.error("AsyncElevenLabs client not imported."); return None, 0

#     client = AsyncElevenLabs(api_key=ELEVENLABS_API_KEY)
#     output_filename = f"tts_elevenlabs_{uuid.uuid4()}.mp3"
#     if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"TTS Output dir '{OUTPUT_DIR}' invalid."); return None, 0
#     output_path = os.path.join(OUTPUT_DIR, output_filename)

#     try:
#         logger.info(f"Requesting speech from ElevenLabs for: '{text[:100]}...' Voice: {ELEVENLABS_VOICE_ID}")
#         audio_stream_iterator = await client.generate(text=text, voice=ELEVENLABS_VOICE_ID, model="eleven_multilingual_v2")
#         if audio_stream_iterator is None: logger.error("ElevenLabs client.generate() returned None."); return None, int((time.time() - start_time) * 1000)
        
#         with open(output_path, "wb") as f:
#             async for chunk in audio_stream_iterator:
#                 if chunk: f.write(chunk)
#         logger.info(f"Finished writing ElevenLabs stream to {output_path}")
        
#         latency = int((time.time() - start_time) * 1000)
#         if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
#              logger.error(f"ElevenLabs output file missing/empty: {output_path}")
#              if os.path.exists(output_path): os.remove(output_path)
#              return None, latency
#         logger.info(f"ElevenLabs speech saved: {output_path} (Latency: {latency}ms)")
#         return output_path, latency
#     except Exception as e:
#         logger.error(f"ElevenLabs TTS Error: {e}", exc_info=True)
#         if os.path.exists(output_path) and os.path.getsize(output_path) == 0:
#             try: os.remove(output_path)
#             except OSError: pass
#         return None, int((time.time() - start_time) * 1000)

# def run_lipsync_inference_sync(cmd: list[str], cwd: str | None = None) -> bool:
#     try:
#         logger.info(f"Executing LipSync command: {' '.join(cmd)}")
#         logger.info(f"Working directory for subprocess: {cwd if cwd else os.getcwd()}")
#         process_env = os.environ.copy()
#         if cwd and os.path.isdir(cwd):
#             python_path_addition = os.path.abspath(cwd)
#             if "PYTHONPATH" in process_env and process_env["PYTHONPATH"]:
#                 process_env["PYTHONPATH"] = f"{python_path_addition}{os.pathsep}{process_env['PYTHONPATH']}"
#             else: process_env["PYTHONPATH"] = python_path_addition
#             logger.info(f"Subprocess PYTHONPATH modified with: {python_path_addition}")
#         elif cwd: logger.error(f"Provided CWD ('{cwd}') invalid. Using default CWD."); cwd = None
#         else: logger.info(f"Subprocess PYTHONPATH (unchanged): {process_env.get('PYTHONPATH', 'Not set')}")

#         process = subprocess.run(
#             cmd, check=False, capture_output=True, text=True, encoding='utf-8', cwd=cwd, env=process_env
#         )
#         if process.stdout: logger.info(f"LipSync subprocess STDOUT:\n{process.stdout.strip()}")
#         if process.stderr: logger.warning(f"LipSync subprocess STDERR:\n{process.stderr.strip()}")
#         if process.returncode == 0: logger.info("LipSync subprocess OK (exit 0)."); return True
#         else: logger.error(f"LipSync subprocess FAILED (exit {process.returncode})."); return False
#     except FileNotFoundError: logger.error(f"Lipsync Error: Cmd/script not found. Exec: '{cmd[0]}', Script: '{cmd[1] if len(cmd)>1 else 'N/A'}'"); return False
#     except subprocess.TimeoutExpired: logger.error("LipSync subprocess timed out."); return False
#     except Exception as e: logger.error(f"Unexpected error in LipSync subprocess: {e}", exc_info=True); return False

# async def generate_lipsync(audio_path: str) -> tuple[str | None, int]:
#     start_time = time.time()
#     model_name = "Diff2Lip"
#     if not LIPSYNC_COMPONENT_READY: logger.error(f"{model_name} component not ready."); return None, 0
    
#     # Ensure audio_path is absolute for the command
#     abs_audio_path = os.path.abspath(audio_path)
#     if not os.path.exists(abs_audio_path): logger.error(f"Lipsync audio path '{abs_audio_path}' invalid."); return None, 0
#     if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"Lipsync Output dir '{OUTPUT_DIR}' invalid."); return None, 0

#     if not all([LIPSYNC_INFERENCE_SCRIPT_PATH, LIPSYNC_CHECKPOINT_PATH, BASE_AVATAR_PATH, DIFF2LIP_ROOT_DIR]):
#         logger.error("Lipsync critical paths not set in env (script, checkpoint, avatar, root_dir)."); return None, 0

#     output_video_filename = f"lipsync_{model_name.lower().replace(' ', '_')}_{uuid.uuid4()}.mp4"
#     output_path_abs = os.path.abspath(os.path.join(OUTPUT_DIR, output_video_filename))

#     cmd = [
#         LIPSYNC_PYTHON_EXECUTABLE,      # Absolute path to python
#         LIPSYNC_INFERENCE_SCRIPT_PATH,  # Should be absolute path to generate.py
#         "--generate_from_filelist", "0", "--is_voxceleb2", "False",
#         "--video_path", BASE_AVATAR_PATH,       # Should be absolute path to avatar
#         "--audio_path", abs_audio_path,         # Absolute path to TTS audio
#         "--out_path", output_path_abs,
#         "--save_orig", "False", "--face_det_batch_size", "64", "--pads", "0,0,0,0",
#         "--model_path", LIPSYNC_CHECKPOINT_PATH, # Should be absolute path to checkpoint
#         "--attention_resolutions", "32,16,8", "--class_cond", "False",
#         "--learn_sigma", "True", "--num_channels", "128",
#         "--num_head_channels", "64", "--num_res_blocks", "2",
#         "--resblock_updown", "True", "--use_fp16", "False", 
#         "--use_scale_shift_norm", "False", "--predict_xstart", "False",
#         "--diffusion_steps", "1000", "--noise_schedule", "linear",
#         "--rescale_timesteps", "False", "--sampling_seed", "7",
#         "--sampling_input_type", "gt", "--sampling_ref_type", "gt",
#         "--timestep_respacing", "ddim25", "--use_ddim", "True",
#         "--nframes", "5", "--nrefer", "1", "--image_size", "128",
#         "--sampling_batch_size", "2", "--face_hide_percentage", "0.5",
#         "--use_ref", "True", "--use_audio", "True", "--audio_as_style", "True",
#     ]
#     if LIPSYNC_CONFIG_PATH and os.path.exists(LIPSYNC_CONFIG_PATH): # LIPSYNC_CONFIG_PATH is already absolute
#         cmd.extend(["--config", LIPSYNC_CONFIG_PATH]); logger.info(f"Using {model_name} config: {LIPSYNC_CONFIG_PATH}")

#     logger.info(f"Preparing {model_name} lipsync. Executing: {' '.join(cmd)}")
#     effective_cwd = DIFF2LIP_ROOT_DIR if DIFF2LIP_ROOT_DIR and os.path.isdir(DIFF2LIP_ROOT_DIR) else None
#     if not effective_cwd: logger.warning(f"DIFF2LIP_ROOT_DIR ('{DIFF2LIP_ROOT_DIR}') invalid. Using default CWD.")
#     logger.info(f"Subprocess CWD for {model_name}: {effective_cwd if effective_cwd else os.getcwd()}")

#     success = await asyncio.to_thread(run_lipsync_inference_sync, cmd, cwd=effective_cwd)
#     latency = int((time.time() - start_time) * 1000)

#     if not success:
#         logger.error(f"{model_name} generation FAILED (subprocess error).")
#         if os.path.exists(output_path_abs):
#             try: os.remove(output_path_abs); logger.info(f"Removed failed output: {output_path_abs}")
#             except OSError as e: logger.warning(f"Could not remove failed file {output_path_abs}: {e}")
#         return None, latency
    
#     if not os.path.exists(output_path_abs):
#         logger.error(f"{model_name} subprocess OK but output NOT FOUND: {output_path_abs}")
#         return None, latency
#     elif os.path.getsize(output_path_abs) == 0:
#         logger.error(f"{model_name} subprocess OK but output IS EMPTY: {output_path_abs}")
#         try: os.remove(output_path_abs); logger.info(f"Removed empty output: {output_path_abs}")
#         except OSError as e: logger.warning(f"Could not remove empty file {output_path_abs}: {e}")
#         return None, latency

#     logger.info(f"{model_name} video generated: {output_path_abs} in {latency}ms")
#     return output_path_abs, latency

# # --- Main block for direct testing (if __name__ == "__main__") ---
# # ... (as before, ensure os.environ is populated if running this directly) ...
# if __name__ == "__main__":
#     # This will only run if you execute "python services.py"
#     # For Colab, you typically call functions directly in cells after defining them.
#     logging.basicConfig(level=logging.DEBUG) # More verbose for direct testing
#     logger_main_test = logging.getLogger("services_direct_test")
#     logger_main_test.info("Running services.py directly for testing...")

#     async def main_test_pipeline():
#         logger_main_test.info("--- Starting Test Pipeline (Direct Run) ---")
#         load_models()
#         if not ELEVENLABS_AVAILABLE: logger_main_test.error("ElevenLabs unavailable."); return
#         text_for_tts = "Hello, this is a test for Diff2Lip using Eleven Labs."
#         tts_output_path, _ = await generate_speech(text_for_tts)
#         if tts_output_path:
#             logger_main_test.info(f"TTS successful: {tts_output_path}")
#             if not LIPSYNC_COMPONENT_READY: logger_main_test.error("Diff2Lip components not ready."); return
#             video_output_path, _ = await generate_lipsync(tts_output_path)
#             if video_output_path: logger_main_test.info(f"Diff2Lip successful: {video_output_path}")
#             else: logger_main_test.error("Diff2Lip generation failed.")
#         else: logger_main_test.error("TTS generation failed.")
#         logger_main_test.info("--- Test Pipeline Complete (Direct Run) ---")
#     try:
#         asyncio.run(main_test_pipeline())
#     except RuntimeError as e_run:
#         if "asyncio.run() cannot be called from a running event loop" in str(e_run):
#             logger_main_test.info("If in Colab/Jupyter, call 'await main_test_pipeline()' in a cell.")
#         else: logger_main_test.error(f"Runtime error: {e_run}", exc_info=True)




















# services.py (Ensuring absolute paths for subprocess)
# video working



# import os
# import time
# import uuid
# import asyncio
# import logging
# from dotenv import load_dotenv
# import groq
# import torch
# import re
# import subprocess
# import sys
# import cv2

# # --- Configure Logger ---
# logger = logging.getLogger(__name__)
# if not logger.hasHandlers():
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#         datefmt='%Y-%m-%d %H:%M:%S'
#     )

# # --- Load Environment Variables ---
# if not os.getenv("PROJECT_ENV_LOADED"):
#     if load_dotenv():
#         logger.info("services.py: Loaded .env variables.")
#     else:
#         logger.info("services.py: No .env found or python-dotenv not installed. Using existing os.environ.")
#     os.environ["PROJECT_ENV_LOADED"] = "True"

# # --- Module-Level Configuration ---
# OUTPUT_DIR_ENV = os.getenv("OUTPUT_DIR", "./output_local_default/")
# try:
#     os.makedirs(OUTPUT_DIR_ENV, exist_ok=True)
#     OUTPUT_DIR = os.path.abspath(OUTPUT_DIR_ENV)
#     logger.info(f"OUTPUT_DIR configured to: {OUTPUT_DIR}")
# except OSError as e:
#     logger.error(f"CRITICAL: Could not create OUTPUT_DIR '{OUTPUT_DIR_ENV}': {e}. Using current dir.")
#     OUTPUT_DIR = os.path.abspath(".")

# WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "base.en")

# DIFF2LIP_ROOT_DIR_ENV = os.getenv("DIFF2LIP_ROOT_DIR")
# DIFF2LIP_ROOT_DIR = os.path.abspath(DIFF2LIP_ROOT_DIR_ENV) if DIFF2LIP_ROOT_DIR_ENV else None

# LIPSYNC_INFERENCE_SCRIPT_PATH_ENV = os.getenv("DIFF2LIP_INFERENCE_SCRIPT_PATH")
# LIPSYNC_INFERENCE_SCRIPT_PATH = os.path.abspath(LIPSYNC_INFERENCE_SCRIPT_PATH_ENV) if LIPSYNC_INFERENCE_SCRIPT_PATH_ENV else None

# LIPSYNC_CHECKPOINT_PATH_ENV = os.getenv("DIFF2LIP_CHECKPOINT_PATH")
# LIPSYNC_CHECKPOINT_PATH = os.path.abspath(LIPSYNC_CHECKPOINT_PATH_ENV) if LIPSYNC_CHECKPOINT_PATH_ENV else None

# LIPSYNC_CONFIG_PATH_ENV = os.getenv("DIFF2LIP_CONFIG_PATH") # Optional
# LIPSYNC_CONFIG_PATH = os.path.abspath(LIPSYNC_CONFIG_PATH_ENV) if LIPSYNC_CONFIG_PATH_ENV else None

# BASE_AVATAR_PATH_ENV = os.getenv("BASE_AVATAR_STILL_IMAGE_PATH")
# BASE_AVATAR_PATH = os.path.abspath(BASE_AVATAR_PATH_ENV) if BASE_AVATAR_PATH_ENV else None

# LIPSYNC_PYTHON_EXECUTABLE = os.getenv("LIPSYNC_PYTHON_EXECUTABLE", sys.executable)
# DEVICE_FROM_ENV = os.getenv("DEVICE", "cuda")

# ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
# ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "p9aflnsbBe1o0aDeQa97")

# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama3-70b-8192")

# try:
#     from elevenlabs.client import AsyncElevenLabs
#     ELEVENLABS_AVAILABLE = True
#     logger.info("Successfully imported ElevenLabs client.")
# except ImportError:
#     AsyncElevenLabs = None
#     ELEVENLABS_AVAILABLE = False
#     logger.warning("ElevenLabs library not found. TTS will fail.")

# whisper_stt_model = None
# LIPSYNC_COMPONENT_READY = False
# EFFECTIVE_DEVICE = None

# def load_models():
#     global whisper_stt_model, LIPSYNC_COMPONENT_READY, EFFECTIVE_DEVICE
#     logger.info("--- Starting Model and Component Loading ---")

#     if EFFECTIVE_DEVICE is None:
#         if DEVICE_FROM_ENV.lower() == "cuda":
#             if not torch.cuda.is_available():
#                 logger.warning("CUDA specified but torch.cuda.is_available() is False. Falling back to CPU.")
#                 EFFECTIVE_DEVICE = "cpu"
#             else:
#                 logger.info("CUDA is available.")
#                 try:
#                     current_device_idx = torch.cuda.current_device()
#                     logger.info(f"Using CUDA device: {torch.cuda.get_device_name(current_device_idx)} (Index: {current_device_idx})")
#                 except Exception as gpu_err: logger.warning(f"Could not get CUDA device name: {gpu_err}.")
#                 EFFECTIVE_DEVICE = "cuda"
#         else:
#             logger.info(f"Device configured to: {DEVICE_FROM_ENV.upper()} in env. Using CPU.")
#             EFFECTIVE_DEVICE = "cpu"
#         logger.info(f"Effective device for models: {EFFECTIVE_DEVICE.upper()}")

#     if WHISPER_MODEL_NAME:
#         try:
#             import whisper
#             logger.info(f"Loading Whisper STT: {WHISPER_MODEL_NAME} onto {EFFECTIVE_DEVICE}...")
#             whisper_stt_model = whisper.load_model(WHISPER_MODEL_NAME, device=EFFECTIVE_DEVICE)
#             logger.info(f"Whisper STT model '{WHISPER_MODEL_NAME}' loaded.")
#         except Exception as e: logger.error(f"Failed to load Whisper STT: {e}", exc_info=True); whisper_stt_model = None
#     else: logger.error("WHISPER_MODEL_NAME not set.")

#     if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not imported. TTS fails.")
#     elif not ELEVENLABS_API_KEY: logger.warning("ELEVENLABS_API_KEY not found. TTS fails.")
#     else: logger.info("ElevenLabs ready for TTS.")

#     logger.info("--- Checking Diff2Lip Configuration ---")
#     paths_ok = True
#     # Use module-level absolute paths for checks
#     for name, path in [
#         ("Diff2Lip Root Dir", DIFF2LIP_ROOT_DIR), ("Diff2Lip Script", LIPSYNC_INFERENCE_SCRIPT_PATH),
#         ("Diff2Lip Checkpoint", LIPSYNC_CHECKPOINT_PATH), ("Base Avatar", BASE_AVATAR_PATH),
#     ]:
#         if not path: logger.error(f"CRITICAL CONFIG: {name} path is not set or resolved."); paths_ok = False; continue
#         if name == "Diff2Lip Root Dir" and not os.path.isdir(path): logger.error(f"{name} not a valid dir: '{path}'"); paths_ok = False
#         elif name != "Diff2Lip Root Dir" and not os.path.exists(path): logger.error(f"{name} not found: '{path}'"); paths_ok = False
    
#     if LIPSYNC_CONFIG_PATH and not os.path.exists(LIPSYNC_CONFIG_PATH): # LIPSYNC_CONFIG_PATH is already absolute
#         logger.warning(f"Diff2Lip Config Path ('{LIPSYNC_CONFIG_PATH}') set but file not found.")

#     if paths_ok:
#         logger.info("Diff2Lip components appear configured.")
#         LIPSYNC_COMPONENT_READY = True
#         if LIPSYNC_INFERENCE_SCRIPT_PATH and os.path.exists(LIPSYNC_INFERENCE_SCRIPT_PATH) and not os.access(LIPSYNC_INFERENCE_SCRIPT_PATH, os.X_OK) and sys.platform != "win32":
#             logger.warning(f"Diff2Lip script {LIPSYNC_INFERENCE_SCRIPT_PATH} may not be executable. Setting.")
#             try: os.chmod(LIPSYNC_INFERENCE_SCRIPT_PATH, 0o755)
#             except Exception as perm_err: logger.error(f"Failed to set execute permission: {perm_err}")
#     else: logger.error("Critical Diff2Lip paths invalid. Lipsync will fail."); LIPSYNC_COMPONENT_READY = False

#     if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.warning("GROQ_API_KEY not found/empty. LLM fails.")
#     else: logger.info("Groq API Key found.")
#     logger.info("--- load_models() checks complete. ---")

# async def transcribe_audio(audio_path: str) -> tuple[str | None, float | None, int]:
#     start_time = time.time()
#     if not whisper_stt_model: logger.error("Whisper STT model not loaded."); return None, None, 0
#     if not os.path.exists(audio_path): logger.error(f"Audio for STT NOT exist: {audio_path}"); return None, None, int((time.time() - start_time) * 1000)
#     try:
#         logger.info(f"Transcribing: {audio_path} on {EFFECTIVE_DEVICE}")
#         result = await asyncio.to_thread(whisper_stt_model.transcribe, audio_path, fp16=(EFFECTIVE_DEVICE.lower() == 'cuda'))
#         text, confidence, latency = result['text'], None, int((time.time() - start_time) * 1000)
#         logger.info(f"Whisper: '{text[:100]}...' Latency: {latency}ms")
#         return text, confidence, latency
#     except Exception as e: logger.error(f"Whisper STT Error: {e}", exc_info=True); return None, None, int((time.time() - start_time) * 1000)

# async def query_llm(user_text: str, session_id: str | None = None) -> tuple[str | None, int]:
#     start_time = time.time()
#     if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.error("Groq API key not set/empty."); return None, 0
#     if not user_text: logger.warning("No text for LLM."); return None, 0
#     try:
#         logger.info(f"Querying Groq (model: {GROQ_MODEL_NAME}) for: '{user_text[:100]}...'")
#         system_prompt = "आप एक सहायक AI वीडियो असिस्टेंट हैं। केवल हिंदी में देवनागरी लिपि का उपयोग करके उत्तर दें। अपने उत्तर संक्षिप्त और मैत्रीपूर्ण रखें।"
#         messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
#         client = groq.AsyncGroq(api_key=GROQ_API_KEY)
#         response = await client.chat.completions.create(model=GROQ_MODEL_NAME, messages=messages, max_tokens=250)
#         llm_response, latency = response.choices[0].message.content.strip(), int((time.time() - start_time) * 1000)
#         logger.info(f"Groq response: '{llm_response[:100]}...' Latency: {latency}ms")
#         return llm_response, latency
#     except Exception as e: logger.error(f"Groq LLM Error: {e}", exc_info=True); return None, int((time.time() - start_time) * 1000)

# async def generate_speech(text: str) -> tuple[str | None, int]:
#     start_time = time.time()
#     if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not available."); return None, 0
#     if not ELEVENLABS_API_KEY: logger.error("ElevenLabs API Key missing."); return None, 0
#     if not text: logger.warning("No text for TTS."); return None, 0
#     if AsyncElevenLabs is None: logger.error("AsyncElevenLabs client not imported."); return None, 0

#     client = AsyncElevenLabs(api_key=ELEVENLABS_API_KEY)
#     output_filename = f"tts_elevenlabs_{uuid.uuid4()}.mp3"
#     if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"TTS Output dir '{OUTPUT_DIR}' invalid."); return None, 0
#     output_path = os.path.join(OUTPUT_DIR, output_filename)

#     try:
#         logger.info(f"Requesting speech from ElevenLabs for: '{text[:100]}...' Voice: {ELEVENLABS_VOICE_ID}")
#         audio_stream_iterator = await client.generate(text=text, voice=ELEVENLABS_VOICE_ID, model="eleven_multilingual_v2")
#         if audio_stream_iterator is None: logger.error("ElevenLabs client.generate() returned None."); return None, int((time.time() - start_time) * 1000)
        
#         with open(output_path, "wb") as f:
#             async for chunk in audio_stream_iterator:
#                 if chunk: f.write(chunk)
#         logger.info(f"Finished writing ElevenLabs stream to {output_path}")
        
#         latency = int((time.time() - start_time) * 1000)
#         if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
#              logger.error(f"ElevenLabs output file missing/empty: {output_path}")
#              if os.path.exists(output_path): os.remove(output_path)
#              return None, latency
#         logger.info(f"ElevenLabs speech saved: {output_path} (Latency: {latency}ms)")
#         return output_path, latency
#     except Exception as e:
#         logger.error(f"ElevenLabs TTS Error: {e}", exc_info=True)
#         if os.path.exists(output_path) and os.path.getsize(output_path) == 0:
#             try: os.remove(output_path)
#             except OSError: pass
#         return None, int((time.time() - start_time) * 1000)

# def run_lipsync_inference_sync(cmd: list[str], cwd: str | None = None) -> bool:
#     try:
#         logger.info(f"Executing LipSync command: {' '.join(cmd)}")
#         logger.info(f"Working directory for subprocess: {cwd if cwd else os.getcwd()}")
#         process_env = os.environ.copy()
#         if cwd and os.path.isdir(cwd):
#             python_path_addition = os.path.abspath(cwd)
#             if "PYTHONPATH" in process_env and process_env["PYTHONPATH"]:
#                 process_env["PYTHONPATH"] = f"{python_path_addition}{os.pathsep}{process_env['PYTHONPATH']}"
#             else: process_env["PYTHONPATH"] = python_path_addition
#             logger.info(f"Subprocess PYTHONPATH modified with: {python_path_addition}")
#         elif cwd: logger.error(f"Provided CWD ('{cwd}') invalid. Using default CWD."); cwd = None
#         else: logger.info(f"Subprocess PYTHONPATH (unchanged): {process_env.get('PYTHONPATH', 'Not set')}")

#         process = subprocess.run(
#             cmd, check=False, capture_output=True, text=True, encoding='utf-8', cwd=cwd, env=process_env
#         )
#         if process.stdout: logger.info(f"LipSync subprocess STDOUT:\n{process.stdout.strip()}")
#         if process.stderr: logger.warning(f"LipSync subprocess STDERR:\n{process.stderr.strip()}")
#         if process.returncode == 0: logger.info("LipSync subprocess OK (exit 0)."); return True
#         else: logger.error(f"LipSync subprocess FAILED (exit {process.returncode})."); return False
#     except FileNotFoundError: logger.error(f"Lipsync Error: Cmd/script not found. Exec: '{cmd[0]}', Script: '{cmd[1] if len(cmd)>1 else 'N/A'}'"); return False
#     except subprocess.TimeoutExpired: logger.error("LipSync subprocess timed out."); return False
#     except Exception as e: logger.error(f"Unexpected error in LipSync subprocess: {e}", exc_info=True); return False

# async def generate_lipsync(audio_path: str) -> tuple[str | None, int]:
#     start_time = time.time()
#     model_name = "Diff2Lip"
#     if not LIPSYNC_COMPONENT_READY: logger.error(f"{model_name} component not ready."); return None, 0

#     abs_audio_path = os.path.abspath(audio_path)
#     if not os.path.exists(abs_audio_path): logger.error(f"Lipsync audio path '{abs_audio_path}' invalid."); return None, 0
#     if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"Lipsync Output dir '{OUTPUT_DIR}' invalid."); return None, 0

#     if not all([LIPSYNC_INFERENCE_SCRIPT_PATH, LIPSYNC_CHECKPOINT_PATH, BASE_AVATAR_PATH, DIFF2LIP_ROOT_DIR]):
#         logger.error("Lipsync critical paths not set in env (script, checkpoint, avatar, root_dir)."); return None, 0

#     output_video_filename = f"lipsync_{model_name.lower().replace(' ', '_')}_{uuid.uuid4()}.mp4"
#     output_path_abs = os.path.abspath(os.path.join(OUTPUT_DIR, output_video_filename))

#     effective_avatar_path = BASE_AVATAR_PATH
#     temp_avatar_image_path = None

#     if BASE_AVATAR_PATH.lower().endswith((".mp4", ".mov", ".avi", ".mkv")): # Check if it's a video
#         logger.info(f"Base avatar is a video: {BASE_AVATAR_PATH}. Extracting first frame.")
#         try:
#             cap = cv2.VideoCapture(BASE_AVATAR_PATH)
#             ret, frame = cap.read()
#             cap.release()
#             if ret and frame is not None:
#                 temp_avatar_filename = f"temp_avatar_first_frame_{uuid.uuid4()}.png"
#                 temp_avatar_image_path = os.path.join(OUTPUT_DIR, temp_avatar_filename) # Save in output dir
#                 cv2.imwrite(temp_avatar_image_path, frame)
#                 effective_avatar_path = temp_avatar_image_path
#                 logger.info(f"Successfully extracted first frame to: {effective_avatar_path}")
#             else:
#                 logger.error(f"Could not read first frame from video avatar: {BASE_AVATAR_PATH}. Using original path.")
#         except Exception as e:
#             logger.error(f"Error extracting first frame from video avatar: {e}. Using original path.")
#     else:
#         logger.info(f"Base avatar is an image: {BASE_AVATAR_PATH}")


#     cmd = [
#         LIPSYNC_PYTHON_EXECUTABLE,
#         LIPSYNC_INFERENCE_SCRIPT_PATH,
#         "--generate_from_filelist", "0", "--is_voxceleb2", "False",
#         "--video_path", effective_avatar_path, # Use the potentially temporary first frame path
#         "--audio_path", abs_audio_path,
#         "--out_path", output_path_abs,
#         "--save_orig", "False", "--face_det_batch_size", "64", "--pads", "0,0,0,0",
#         "--model_path", LIPSYNC_CHECKPOINT_PATH,
#         # ... rest of the arguments ...
#         "--attention_resolutions", "32,16,8", "--class_cond", "False",
#         "--learn_sigma", "True", "--num_channels", "128",
#         "--num_head_channels", "64", "--num_res_blocks", "2",
#         "--resblock_updown", "True", "--use_fp16", "False",
#         "--use_scale_shift_norm", "False", "--predict_xstart", "False",
#         "--diffusion_steps", "1000", "--noise_schedule", "linear",
#         "--rescale_timesteps", "False", "--sampling_seed", "7",
#         "--sampling_input_type", "gt", "--sampling_ref_type", "gt",
#         "--timestep_respacing", "ddim25", "--use_ddim", "True",
#         "--nframes", "5", "--nrefer", "1", "--image_size", "128",
#         "--sampling_batch_size", "2", "--face_hide_percentage", "0.5",
#         "--use_ref", "True", "--use_audio", "True", "--audio_as_style", "True",
#     ]
#     if LIPSYNC_CONFIG_PATH and os.path.exists(LIPSYNC_CONFIG_PATH):
#         cmd.extend(["--config", LIPSYNC_CONFIG_PATH]); logger.info(f"Using {model_name} config: {LIPSYNC_CONFIG_PATH}")

#     logger.info(f"Preparing {model_name} lipsync. Executing with avatar: {effective_avatar_path}")
#     effective_cwd = DIFF2LIP_ROOT_DIR if DIFF2LIP_ROOT_DIR and os.path.isdir(DIFF2LIP_ROOT_DIR) else None
#     if not effective_cwd: logger.warning(f"DIFF2LIP_ROOT_DIR ('{DIFF2LIP_ROOT_DIR}') invalid. Using default CWD.")
#     logger.info(f"Subprocess CWD for {model_name}: {effective_cwd if effective_cwd else os.getcwd()}")

#     success = await asyncio.to_thread(run_lipsync_inference_sync, cmd, cwd=effective_cwd)
#     latency = int((time.time() - start_time) * 1000)

#     # Cleanup temporary first frame image
#     if temp_avatar_image_path and os.path.exists(temp_avatar_image_path):
#         try:
#             os.remove(temp_avatar_image_path)
#             logger.info(f"Removed temporary avatar frame: {temp_avatar_image_path}")
#         except OSError as e:
#             logger.warning(f"Could not remove temporary avatar frame {temp_avatar_image_path}: {e}")
#     # ... (rest of the function, error handling, etc.) ...
#     if not success:
#         logger.error(f"{model_name} generation FAILED (subprocess error).")
#         # ...
#         return None, latency
#     # ...
#     logger.info(f"{model_name} video generated: {output_path_abs} in {latency}ms")
#     return output_path_abs, latency

# # --- Main block for direct testing (if __name__ == "__main__") ---
# # ... (as before, ensure os.environ is populated if running this directly) ...
# if __name__ == "__main__":
#     # This will only run if you execute "python services.py"
#     # For Colab, you typically call functions directly in cells after defining them.
#     logging.basicConfig(level=logging.DEBUG) # More verbose for direct testing
#     logger_main_test = logging.getLogger("services_direct_test")
#     logger_main_test.info("Running services.py directly for testing...")

#     async def main_test_pipeline():
#         logger_main_test.info("--- Starting Test Pipeline (Direct Run) ---")
#         load_models()
#         if not ELEVENLABS_AVAILABLE: logger_main_test.error("ElevenLabs unavailable."); return
#         text_for_tts = "Hello, this is a test for Diff2Lip using Eleven Labs."
#         tts_output_path, _ = await generate_speech(text_for_tts)
#         if tts_output_path:
#             logger_main_test.info(f"TTS successful: {tts_output_path}")
#             if not LIPSYNC_COMPONENT_READY: logger_main_test.error("Diff2Lip components not ready."); return
#             video_output_path, _ = await generate_lipsync(tts_output_path)
#             if video_output_path: logger_main_test.info(f"Diff2Lip successful: {video_output_path}")
#             else: logger_main_test.error("Diff2Lip generation failed.")
#         else: logger_main_test.error("TTS generation failed.")
#         logger_main_test.info("--- Test Pipeline Complete (Direct Run) ---")
#     try:
#         asyncio.run(main_test_pipeline())
#     except RuntimeError as e_run:
#         if "asyncio.run() cannot be called from a running event loop" in str(e_run):
#             logger_main_test.info("If in Colab/Jupyter, call 'await main_test_pipeline()' in a cell.")
#         else: logger_main_test.error(f"Runtime error: {e_run}", exc_info=True)






















# gif working


# services.py (Ensuring absolute paths for subprocess)

# import os
# import time
# import uuid
# import asyncio
# import logging
# from dotenv import load_dotenv
# import groq
# import torch
# import re
# import subprocess
# import sys
# import cv2 # For video frame extraction (MP4, etc.)
# from PIL import Image # For GIF frame extraction

# # --- Configure Logger ---
# logger = logging.getLogger(__name__)
# if not logger.hasHandlers():
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#         datefmt='%Y-%m-%d %H:%M:%S'
#     )

# # --- Load Environment Variables ---
# if not os.getenv("PROJECT_ENV_LOADED"):
#     if load_dotenv():
#         logger.info("services.py: Loaded .env variables.")
#     else:
#         logger.info("services.py: No .env found or python-dotenv not installed. Using existing os.environ.")
#     os.environ["PROJECT_ENV_LOADED"] = "True"

# # --- Module-Level Configuration ---
# OUTPUT_DIR_ENV = os.getenv("OUTPUT_DIR", "./output_local_default/")
# try:
#     os.makedirs(OUTPUT_DIR_ENV, exist_ok=True)
#     OUTPUT_DIR = os.path.abspath(OUTPUT_DIR_ENV)
#     logger.info(f"OUTPUT_DIR configured to: {OUTPUT_DIR}")
# except OSError as e:
#     logger.error(f"CRITICAL: Could not create OUTPUT_DIR '{OUTPUT_DIR_ENV}': {e}. Using current dir.")
#     OUTPUT_DIR = os.path.abspath(".")

# WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "base.en")

# DIFF2LIP_ROOT_DIR_ENV = os.getenv("DIFF2LIP_ROOT_DIR")
# DIFF2LIP_ROOT_DIR = os.path.abspath(DIFF2LIP_ROOT_DIR_ENV) if DIFF2LIP_ROOT_DIR_ENV else None

# LIPSYNC_INFERENCE_SCRIPT_PATH_ENV = os.getenv("DIFF2LIP_INFERENCE_SCRIPT_PATH")
# LIPSYNC_INFERENCE_SCRIPT_PATH = os.path.abspath(LIPSYNC_INFERENCE_SCRIPT_PATH_ENV) if LIPSYNC_INFERENCE_SCRIPT_PATH_ENV else None

# LIPSYNC_CHECKPOINT_PATH_ENV = os.getenv("DIFF2LIP_CHECKPOINT_PATH")
# LIPSYNC_CHECKPOINT_PATH = os.path.abspath(LIPSYNC_CHECKPOINT_PATH_ENV) if LIPSYNC_CHECKPOINT_PATH_ENV else None

# LIPSYNC_CONFIG_PATH_ENV = os.getenv("DIFF2LIP_CONFIG_PATH") # Optional
# LIPSYNC_CONFIG_PATH = os.path.abspath(LIPSYNC_CONFIG_PATH_ENV) if LIPSYNC_CONFIG_PATH_ENV else None

# BASE_AVATAR_PATH_ENV = os.getenv("BASE_AVATAR_STILL_IMAGE_PATH")
# BASE_AVATAR_PATH = os.path.abspath(BASE_AVATAR_PATH_ENV) if BASE_AVATAR_PATH_ENV else None

# LIPSYNC_PYTHON_EXECUTABLE = os.getenv("LIPSYNC_PYTHON_EXECUTABLE", sys.executable)
# DEVICE_FROM_ENV = os.getenv("DEVICE", "cuda")

# ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
# ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "p9aflnsbBe1o0aDeQa97")

# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama3-70b-8192")

# try:
#     from elevenlabs.client import AsyncElevenLabs
#     ELEVENLABS_AVAILABLE = True
#     logger.info("Successfully imported ElevenLabs client.")
# except ImportError:
#     AsyncElevenLabs = None
#     ELEVENLABS_AVAILABLE = False
#     logger.warning("ElevenLabs library not found. TTS will fail.")

# whisper_stt_model = None
# LIPSYNC_COMPONENT_READY = False
# EFFECTIVE_DEVICE = None

# def load_models():
#     global whisper_stt_model, LIPSYNC_COMPONENT_READY, EFFECTIVE_DEVICE
#     logger.info("--- Starting Model and Component Loading ---")

#     if EFFECTIVE_DEVICE is None:
#         if DEVICE_FROM_ENV.lower() == "cuda":
#             if not torch.cuda.is_available():
#                 logger.warning("CUDA specified but torch.cuda.is_available() is False. Falling back to CPU.")
#                 EFFECTIVE_DEVICE = "cpu"
#             else:
#                 logger.info("CUDA is available.")
#                 try:
#                     current_device_idx = torch.cuda.current_device()
#                     logger.info(f"Using CUDA device: {torch.cuda.get_device_name(current_device_idx)} (Index: {current_device_idx})")
#                 except Exception as gpu_err: logger.warning(f"Could not get CUDA device name: {gpu_err}.")
#                 EFFECTIVE_DEVICE = "cuda"
#         else:
#             logger.info(f"Device configured to: {DEVICE_FROM_ENV.upper()} in env. Using CPU.")
#             EFFECTIVE_DEVICE = "cpu"
#         logger.info(f"Effective device for models: {EFFECTIVE_DEVICE.upper()}")

#     if WHISPER_MODEL_NAME:
#         try:
#             import whisper
#             logger.info(f"Loading Whisper STT: {WHISPER_MODEL_NAME} onto {EFFECTIVE_DEVICE}...")
#             whisper_stt_model = whisper.load_model(WHISPER_MODEL_NAME, device=EFFECTIVE_DEVICE)
#             logger.info(f"Whisper STT model '{WHISPER_MODEL_NAME}' loaded.")
#         except Exception as e: logger.error(f"Failed to load Whisper STT: {e}", exc_info=True); whisper_stt_model = None
#     else: logger.error("WHISPER_MODEL_NAME not set.")

#     if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not imported. TTS fails.")
#     elif not ELEVENLABS_API_KEY: logger.warning("ELEVENLABS_API_KEY not found. TTS fails.")
#     else: logger.info("ElevenLabs ready for TTS.")

#     logger.info("--- Checking Diff2Lip Configuration ---")
#     paths_ok = True
#     # Use module-level absolute paths for checks
#     for name, path_val in [ # Renamed path to path_val to avoid conflict with os.path
#         ("Diff2Lip Root Dir", DIFF2LIP_ROOT_DIR), ("Diff2Lip Script", LIPSYNC_INFERENCE_SCRIPT_PATH),
#         ("Diff2Lip Checkpoint", LIPSYNC_CHECKPOINT_PATH), ("Base Avatar", BASE_AVATAR_PATH),
#     ]:
#         if not path_val: logger.error(f"CRITICAL CONFIG: {name} path is not set or resolved."); paths_ok = False; continue
#         if name == "Diff2Lip Root Dir" and not os.path.isdir(path_val): logger.error(f"{name} not a valid dir: '{path_val}'"); paths_ok = False
#         elif name != "Diff2Lip Root Dir" and not os.path.exists(path_val): logger.error(f"{name} not found: '{path_val}'"); paths_ok = False
    
#     if LIPSYNC_CONFIG_PATH and not os.path.exists(LIPSYNC_CONFIG_PATH): # LIPSYNC_CONFIG_PATH is already absolute
#         logger.warning(f"Diff2Lip Config Path ('{LIPSYNC_CONFIG_PATH}') set but file not found.")

#     if paths_ok:
#         logger.info("Diff2Lip components appear configured.")
#         LIPSYNC_COMPONENT_READY = True
#         if LIPSYNC_INFERENCE_SCRIPT_PATH and os.path.exists(LIPSYNC_INFERENCE_SCRIPT_PATH) and not os.access(LIPSYNC_INFERENCE_SCRIPT_PATH, os.X_OK) and sys.platform != "win32":
#             logger.warning(f"Diff2Lip script {LIPSYNC_INFERENCE_SCRIPT_PATH} may not be executable. Setting.")
#             try: os.chmod(LIPSYNC_INFERENCE_SCRIPT_PATH, 0o755)
#             except Exception as perm_err: logger.error(f"Failed to set execute permission: {perm_err}")
#     else: logger.error("Critical Diff2Lip paths invalid. Lipsync will fail."); LIPSYNC_COMPONENT_READY = False

#     if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.warning("GROQ_API_KEY not found/empty. LLM fails.")
#     else: logger.info("Groq API Key found.")
#     logger.info("--- load_models() checks complete. ---")

# async def transcribe_audio(audio_path: str) -> tuple[str | None, float | None, int]:
#     start_time = time.time()
#     if not whisper_stt_model: logger.error("Whisper STT model not loaded."); return None, None, 0
#     if not os.path.exists(audio_path): logger.error(f"Audio for STT NOT exist: {audio_path}"); return None, None, int((time.time() - start_time) * 1000)
#     try:
#         logger.info(f"Transcribing: {audio_path} on {EFFECTIVE_DEVICE}")
#         result = await asyncio.to_thread(whisper_stt_model.transcribe, audio_path, fp16=(EFFECTIVE_DEVICE.lower() == 'cuda'))
#         text, confidence, latency = result['text'], None, int((time.time() - start_time) * 1000)
#         logger.info(f"Whisper: '{text[:100]}...' Latency: {latency}ms")
#         return text, confidence, latency
#     except Exception as e: logger.error(f"Whisper STT Error: {e}", exc_info=True); return None, None, int((time.time() - start_time) * 1000)

# async def query_llm(user_text: str, session_id: str | None = None) -> tuple[str | None, int]:
#     start_time = time.time()
#     if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.error("Groq API key not set/empty."); return None, 0
#     if not user_text: logger.warning("No text for LLM."); return None, 0
#     try:
#         logger.info(f"Querying Groq (model: {GROQ_MODEL_NAME}) for: '{user_text[:100]}...'")
#         system_prompt = "आप एक सहायक AI वीडियो असिस्टेंट हैं। केवल हिंदी में देवनागरी लिपि का उपयोग करके उत्तर दें। अपने उत्तर संक्षिप्त और मैत्रीपूर्ण रखें।"
#         messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
#         client = groq.AsyncGroq(api_key=GROQ_API_KEY)
#         response = await client.chat.completions.create(model=GROQ_MODEL_NAME, messages=messages, max_tokens=250)
#         llm_response, latency = response.choices[0].message.content.strip(), int((time.time() - start_time) * 1000)
#         logger.info(f"Groq response: '{llm_response[:100]}...' Latency: {latency}ms")
#         return llm_response, latency
#     except Exception as e: logger.error(f"Groq LLM Error: {e}", exc_info=True); return None, int((time.time() - start_time) * 1000)

# async def generate_speech(text: str) -> tuple[str | None, int]:
#     start_time = time.time()
#     if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not available."); return None, 0
#     if not ELEVENLABS_API_KEY: logger.error("ElevenLabs API Key missing."); return None, 0
#     if not text: logger.warning("No text for TTS."); return None, 0
#     if AsyncElevenLabs is None: logger.error("AsyncElevenLabs client not imported."); return None, 0

#     client = AsyncElevenLabs(api_key=ELEVENLABS_API_KEY)
#     output_filename = f"tts_elevenlabs_{uuid.uuid4()}.mp3"
#     if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"TTS Output dir '{OUTPUT_DIR}' invalid."); return None, 0
#     output_path_tts = os.path.join(OUTPUT_DIR, output_filename) # Renamed to avoid conflict

#     try:
#         logger.info(f"Requesting speech from ElevenLabs for: '{text[:100]}...' Voice: {ELEVENLABS_VOICE_ID}")
#         audio_stream_iterator = await client.generate(text=text, voice=ELEVENLABS_VOICE_ID, model="eleven_multilingual_v2")
#         if audio_stream_iterator is None: logger.error("ElevenLabs client.generate() returned None."); return None, int((time.time() - start_time) * 1000)
        
#         with open(output_path_tts, "wb") as f:
#             async for chunk in audio_stream_iterator:
#                 if chunk: f.write(chunk)
#         logger.info(f"Finished writing ElevenLabs stream to {output_path_tts}")
        
#         latency = int((time.time() - start_time) * 1000)
#         if not os.path.exists(output_path_tts) or os.path.getsize(output_path_tts) == 0:
#              logger.error(f"ElevenLabs output file missing/empty: {output_path_tts}")
#              if os.path.exists(output_path_tts): os.remove(output_path_tts)
#              return None, latency
#         logger.info(f"ElevenLabs speech saved: {output_path_tts} (Latency: {latency}ms)")
#         return output_path_tts, latency
#     except Exception as e:
#         logger.error(f"ElevenLabs TTS Error: {e}", exc_info=True)
#         if os.path.exists(output_path_tts) and os.path.getsize(output_path_tts) == 0:
#             try: os.remove(output_path_tts)
#             except OSError: pass
#         return None, int((time.time() - start_time) * 1000)

# def run_lipsync_inference_sync(cmd: list[str], cwd: str | None = None) -> bool:
#     try:
#         logger.info(f"Executing LipSync command: {' '.join(cmd)}")
#         logger.info(f"Working directory for subprocess: {cwd if cwd else os.getcwd()}")
#         process_env = os.environ.copy()
#         if cwd and os.path.isdir(cwd):
#             python_path_addition = os.path.abspath(cwd)
#             if "PYTHONPATH" in process_env and process_env["PYTHONPATH"]:
#                 process_env["PYTHONPATH"] = f"{python_path_addition}{os.pathsep}{process_env['PYTHONPATH']}"
#             else: process_env["PYTHONPATH"] = python_path_addition
#             logger.info(f"Subprocess PYTHONPATH modified with: {python_path_addition}")
#         elif cwd: logger.error(f"Provided CWD ('{cwd}') invalid. Using default CWD."); cwd = None
#         else: logger.info(f"Subprocess PYTHONPATH (unchanged): {process_env.get('PYTHONPATH', 'Not set')}")

#         process = subprocess.run(
#             cmd, check=False, capture_output=True, text=True, encoding='utf-8', cwd=cwd, env=process_env
#         )
#         if process.stdout: logger.info(f"LipSync subprocess STDOUT:\n{process.stdout.strip()}")
#         if process.stderr: logger.warning(f"LipSync subprocess STDERR:\n{process.stderr.strip()}")
#         if process.returncode == 0: logger.info("LipSync subprocess OK (exit 0)."); return True
#         else: logger.error(f"LipSync subprocess FAILED (exit {process.returncode})."); return False
#     except FileNotFoundError: logger.error(f"Lipsync Error: Cmd/script not found. Exec: '{cmd[0]}', Script: '{cmd[1] if len(cmd)>1 else 'N/A'}'"); return False
#     except subprocess.TimeoutExpired: logger.error("LipSync subprocess timed out."); return False
#     except Exception as e: logger.error(f"Unexpected error in LipSync subprocess: {e}", exc_info=True); return False

# async def generate_lipsync(audio_path: str) -> tuple[str | None, int]:
#     start_time = time.time()
#     model_name = "Diff2Lip"
#     if not LIPSYNC_COMPONENT_READY: logger.error(f"{model_name} component not ready."); return None, 0
    
#     abs_audio_path = os.path.abspath(audio_path)
#     if not os.path.exists(abs_audio_path): logger.error(f"Lipsync audio path '{abs_audio_path}' invalid."); return None, 0
#     if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"Lipsync Output dir '{OUTPUT_DIR}' invalid."); return None, 0

#     if not all([LIPSYNC_INFERENCE_SCRIPT_PATH, LIPSYNC_CHECKPOINT_PATH, BASE_AVATAR_PATH, DIFF2LIP_ROOT_DIR]):
#         logger.error("Lipsync critical paths not set in env (script, checkpoint, avatar, root_dir)."); return None, 0

#     output_video_filename = f"lipsync_{model_name.lower().replace(' ', '_')}_{uuid.uuid4()}.mp4"
#     output_path_abs = os.path.abspath(os.path.join(OUTPUT_DIR, output_video_filename))

#     effective_avatar_path = BASE_AVATAR_PATH
#     temp_avatar_image_path = None # To store path of temporary extracted frame

#     # Check if BASE_AVATAR_PATH is a video or GIF that needs first-frame extraction
#     if BASE_AVATAR_PATH.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
#         logger.info(f"Base avatar is a video: {BASE_AVATAR_PATH}. Extracting first frame using OpenCV.")
#         try:
#             cap = cv2.VideoCapture(BASE_AVATAR_PATH)
#             if not cap.isOpened():
#                 logger.error(f"Could not open video avatar for frame extraction: {BASE_AVATAR_PATH}. Using original path.")
#             else:
#                 ret, frame = cap.read()
#                 cap.release()
#                 if ret and frame is not None:
#                     temp_avatar_filename = f"temp_avatar_first_frame_{uuid.uuid4()}.png"
#                     temp_avatar_image_path = os.path.join(OUTPUT_DIR, temp_avatar_filename)
#                     cv2.imwrite(temp_avatar_image_path, frame)
#                     effective_avatar_path = temp_avatar_image_path
#                     logger.info(f"Successfully extracted first frame from video to: {effective_avatar_path}")
#                 else:
#                     logger.error(f"Could not read first frame from video avatar: {BASE_AVATAR_PATH}. Using original path.")
#         except Exception as e:
#             logger.error(f"Error extracting first frame from video avatar: {e}. Using original path.")
#             if temp_avatar_image_path and os.path.exists(temp_avatar_image_path): # Cleanup if write failed mid-way
#                  try: os.remove(temp_avatar_image_path)
#                  except OSError: pass
#             temp_avatar_image_path = None # Ensure it's None if extraction failed
#             effective_avatar_path = BASE_AVATAR_PATH # Fallback
            
#     elif BASE_AVATAR_PATH.lower().endswith(".gif"):
#         logger.info(f"Base avatar is a GIF: {BASE_AVATAR_PATH}. Extracting first frame using Pillow.")
#         try:
#             with Image.open(BASE_AVATAR_PATH) as img:
#                 img.seek(0) # Go to the first frame
#                 if img.mode != 'RGB': # Convert to RGB if necessary for broader compatibility
#                     img = img.convert('RGB')
#                 temp_avatar_filename = f"temp_avatar_first_frame_{uuid.uuid4()}.png"
#                 temp_avatar_image_path = os.path.join(OUTPUT_DIR, temp_avatar_filename)
#                 img.save(temp_avatar_image_path, "PNG")
#                 effective_avatar_path = temp_avatar_image_path
#                 logger.info(f"Successfully extracted first frame from GIF to: {effective_avatar_path}")
#         except FileNotFoundError:
#             logger.error(f"GIF file not found: {BASE_AVATAR_PATH}. Using original path.")
#             effective_avatar_path = BASE_AVATAR_PATH # Fallback
#         except Exception as e:
#             logger.error(f"Error extracting first frame from GIF avatar: {e}. Using original path.")
#             if temp_avatar_image_path and os.path.exists(temp_avatar_image_path): # Cleanup if write failed mid-way
#                  try: os.remove(temp_avatar_image_path)
#                  except OSError: pass
#             temp_avatar_image_path = None # Ensure it's None if extraction failed
#             effective_avatar_path = BASE_AVATAR_PATH # Fallback
#     else:
#         logger.info(f"Base avatar is a standard image or unhandled type: {BASE_AVATAR_PATH}")

#     cmd = [
#         LIPSYNC_PYTHON_EXECUTABLE,
#         LIPSYNC_INFERENCE_SCRIPT_PATH,
#         "--generate_from_filelist", "0", "--is_voxceleb2", "False",
#         "--video_path", effective_avatar_path, # Use the processed avatar path
#         "--audio_path", abs_audio_path,
#         "--out_path", output_path_abs,
#         "--save_orig", "False", "--face_det_batch_size", "64", "--pads", "10,25,10,10",
#         "--model_path", LIPSYNC_CHECKPOINT_PATH,
#         "--attention_resolutions", "32,16,8", "--class_cond", "False",
#         "--learn_sigma", "True", "--num_channels", "128",
#         "--num_head_channels", "64", "--num_res_blocks", "2",
#         "--resblock_updown", "True", "--use_fp16", "True", 
#         "--use_scale_shift_norm", "False", "--predict_xstart", "False",
#         "--diffusion_steps", "1000", "--noise_schedule", "linear",
#         "--rescale_timesteps", "False", "--sampling_seed", "7",
#         "--sampling_input_type", "gt", "--sampling_ref_type", "gt",
#         "--timestep_respacing", "ddim25", "--use_ddim", "True",
#         "--nframes", "5", "--nrefer", "1", "--image_size", "128",
#         "--sampling_batch_size", "16", "--face_hide_percentage", "0.5",
#         "--use_ref", "True", "--use_audio", "True", "--audio_as_style", "True",
#     ]
#     if LIPSYNC_CONFIG_PATH and os.path.exists(LIPSYNC_CONFIG_PATH):
#         cmd.extend(["--config", LIPSYNC_CONFIG_PATH]); logger.info(f"Using {model_name} config: {LIPSYNC_CONFIG_PATH}")

#     logger.info(f"Preparing {model_name} lipsync. Executing with avatar: {effective_avatar_path}")
#     effective_cwd = DIFF2LIP_ROOT_DIR if DIFF2LIP_ROOT_DIR and os.path.isdir(DIFF2LIP_ROOT_DIR) else None
#     if not effective_cwd: logger.warning(f"DIFF2LIP_ROOT_DIR ('{DIFF2LIP_ROOT_DIR}') invalid. Using default CWD.")
#     logger.info(f"Subprocess CWD for {model_name}: {effective_cwd if effective_cwd else os.getcwd()}")

#     success = await asyncio.to_thread(run_lipsync_inference_sync, cmd, cwd=effective_cwd)
#     latency = int((time.time() - start_time) * 1000)

#     # Cleanup temporary first frame image (if created)
#     if temp_avatar_image_path and os.path.exists(temp_avatar_image_path):
#         try:
#             os.remove(temp_avatar_image_path)
#             logger.info(f"Removed temporary avatar frame: {temp_avatar_image_path}")
#         except OSError as e:
#             logger.warning(f"Could not remove temporary avatar frame {temp_avatar_image_path}: {e}")
    
#     if not success:
#         logger.error(f"{model_name} generation FAILED (subprocess error).")
#         if os.path.exists(output_path_abs): # Check if failed output was created
#             try: 
#                 os.remove(output_path_abs)
#                 logger.info(f"Removed failed output video: {output_path_abs}")
#             except OSError as e_rem_fail: 
#                 logger.warning(f"Could not remove failed output video {output_path_abs}: {e_rem_fail}")
#         return None, latency
    
#     if not os.path.exists(output_path_abs):
#         logger.error(f"{model_name} subprocess OK but output NOT FOUND: {output_path_abs}")
#         return None, latency
#     elif os.path.getsize(output_path_abs) == 0:
#         logger.error(f"{model_name} subprocess OK but output IS EMPTY: {output_path_abs}")
#         try: 
#             os.remove(output_path_abs)
#             logger.info(f"Removed empty output video: {output_path_abs}")
#         except OSError as e_rem_empty: 
#             logger.warning(f"Could not remove empty output video {output_path_abs}: {e_rem_empty}")
#         return None, latency

#     logger.info(f"{model_name} video generated: {output_path_abs} in {latency}ms")
#     return output_path_abs, latency

# # --- Main block for direct testing (if __name__ == "__main__") ---
# if __name__ == "__main__":
#     logging.basicConfig(level=logging.DEBUG) 
#     logger_main_test = logging.getLogger("services_direct_test")
#     logger_main_test.info("Running services.py directly for testing...")

#     # --- ENSURE THESE ARE SET IN .env OR HERE FOR DIRECT TESTING ---
#     # Example:
#     # os.environ["OUTPUT_DIR"] = "./test_output"
#     # os.environ["DIFF2LIP_ROOT_DIR"] = "../diff2lip_torch1.10" # Path to diff2lip main folder
#     # os.environ["DIFF2LIP_INFERENCE_SCRIPT_PATH"] = "../diff2lip_torch1.10/generate.py"
#     # os.environ["DIFF2LIP_CHECKPOINT_PATH"] = "../diff2lip_torch1.10/checkpoints/e7.24.1.3_model260000_paper.pt"
#     # os.environ["BASE_AVATAR_STILL_IMAGE_PATH"] = "./avatar_test.png" # or .mp4 or .gif
#     # os.environ["ELEVENLABS_API_KEY"] = "YOUR_ELEVENLABS_KEY"
#     # os.environ["LIPSYNC_PYTHON_EXECUTABLE"] = sys.executable # Or your specific python for diff2lip
#     # --- END OF EXAMPLE ENV VARS FOR TESTING ---
#     if not load_dotenv(): # Reload for direct run if .env is used and vars aren't pre-set
#         logger_main_test.info("No .env found or python-dotenv not installed for direct run.")


#     async def main_test_pipeline():
#         logger_main_test.info("--- Starting Test Pipeline (Direct Run) ---")
        
#         # Re-initialize paths based on potentially reloaded .env
#         global OUTPUT_DIR, DIFF2LIP_ROOT_DIR, LIPSYNC_INFERENCE_SCRIPT_PATH, LIPSYNC_CHECKPOINT_PATH, BASE_AVATAR_PATH
#         global ELEVENLABS_API_KEY, LIPSYNC_PYTHON_EXECUTABLE

#         OUTPUT_DIR_ENV_TEST = os.getenv("OUTPUT_DIR", "./output_local_default/")
#         try:
#             os.makedirs(OUTPUT_DIR_ENV_TEST, exist_ok=True)
#             OUTPUT_DIR = os.path.abspath(OUTPUT_DIR_ENV_TEST)
#         except OSError: OUTPUT_DIR = os.path.abspath(".")
#         logger_main_test.info(f"Test OUTPUT_DIR: {OUTPUT_DIR}")


#         DIFF2LIP_ROOT_DIR_ENV_TEST = os.getenv("DIFF2LIP_ROOT_DIR")
#         DIFF2LIP_ROOT_DIR = os.path.abspath(DIFF2LIP_ROOT_DIR_ENV_TEST) if DIFF2LIP_ROOT_DIR_ENV_TEST else None

#         LIPSYNC_INFERENCE_SCRIPT_PATH_ENV_TEST = os.getenv("DIFF2LIP_INFERENCE_SCRIPT_PATH")
#         LIPSYNC_INFERENCE_SCRIPT_PATH = os.path.abspath(LIPSYNC_INFERENCE_SCRIPT_PATH_ENV_TEST) if LIPSYNC_INFERENCE_SCRIPT_PATH_ENV_TEST else None
        
#         LIPSYNC_CHECKPOINT_PATH_ENV_TEST = os.getenv("DIFF2LIP_CHECKPOINT_PATH")
#         LIPSYNC_CHECKPOINT_PATH = os.path.abspath(LIPSYNC_CHECKPOINT_PATH_ENV_TEST) if LIPSYNC_CHECKPOINT_PATH_ENV_TEST else None

#         BASE_AVATAR_PATH_ENV_TEST = os.getenv("BASE_AVATAR_STILL_IMAGE_PATH")
#         BASE_AVATAR_PATH = os.path.abspath(BASE_AVATAR_PATH_ENV_TEST) if BASE_AVATAR_PATH_ENV_TEST else None
        
#         LIPSYNC_PYTHON_EXECUTABLE = os.getenv("LIPSYNC_PYTHON_EXECUTABLE", sys.executable)
#         ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")


#         load_models() # Load models and check components based on current env

#         if not BASE_AVATAR_PATH or not os.path.exists(BASE_AVATAR_PATH):
#             logger_main_test.error(f"BASE_AVATAR_STILL_IMAGE_PATH ('{BASE_AVATAR_PATH}') not set or file not found. Cannot run test.")
#             return

#         if not ELEVENLABS_AVAILABLE or not ELEVENLABS_API_KEY: 
#             logger_main_test.error("ElevenLabs unavailable or API Key missing. Cannot run TTS part of test.")
#             return
        
#         text_for_tts = "Hello, this is a test for Diff2Lip using Eleven Labs, with a dynamic avatar source."
#         logger_main_test.info(f"Test TTS text: {text_for_tts}")
#         tts_output_path, tts_latency = await generate_speech(text_for_tts)
        
#         if tts_output_path:
#             logger_main_test.info(f"TTS successful: {tts_output_path}, Latency: {tts_latency}ms")
#             if not LIPSYNC_COMPONENT_READY: 
#                 logger_main_test.error("Diff2Lip components not ready after load_models. Cannot run lipsync.")
#                 return
            
#             logger_main_test.info(f"Attempting lipsync with audio: {tts_output_path} and avatar: {BASE_AVATAR_PATH}")
#             video_output_path, lipsync_latency = await generate_lipsync(tts_output_path)
            
#             if video_output_path: 
#                 logger_main_test.info(f"Diff2Lip successful: {video_output_path}, Latency: {lipsync_latency}ms")
#             else: 
#                 logger_main_test.error("Diff2Lip generation failed.")
#         else: 
#             logger_main_test.error("TTS generation failed.")
#         logger_main_test.info("--- Test Pipeline Complete (Direct Run) ---")

#     try:
#         asyncio.run(main_test_pipeline())
#     except RuntimeError as e_run:
#         if "asyncio.run() cannot be called from a running event loop" in str(e_run):
#             logger_main_test.info("If in Colab/Jupyter, call 'await main_test_pipeline()' in a cell.")
#         else: logger_main_test.error(f"Runtime error during test: {e_run}", exc_info=True)
#     except Exception as e_test_main:
#         logger_main_test.error(f"An unexpected error occurred in the test pipeline: {e_test_main}", exc_info=True)

























# /////////////////////////////////////////////////////////////////////






import os
import time
import uuid
import asyncio
import logging
from dotenv import load_dotenv
import groq
import torch
import re
import subprocess
import sys
import cv2 # For video frame extraction (MP4, etc.)
from PIL import Image # For GIF frame extraction

# --- Configure Logger ---
logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

# --- Load Environment Variables ---
if not os.getenv("PROJECT_ENV_LOADED"):
    if load_dotenv():
        logger.info("services.py: Loaded .env variables.")
    else:
        logger.info("services.py: No .env found or python-dotenv not installed. Using existing os.environ.")
    os.environ["PROJECT_ENV_LOADED"] = "True"

# --- Module-Level Configuration ---
OUTPUT_DIR_ENV = os.getenv("OUTPUT_DIR", "./output_local_default/")
try:
    os.makedirs(OUTPUT_DIR_ENV, exist_ok=True)
    OUTPUT_DIR = os.path.abspath(OUTPUT_DIR_ENV)
    logger.info(f"OUTPUT_DIR configured to: {OUTPUT_DIR}")
except OSError as e:
    logger.error(f"CRITICAL: Could not create OUTPUT_DIR '{OUTPUT_DIR_ENV}': {e}. Using current dir.")
    OUTPUT_DIR = os.path.abspath(".")

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "base.en")

DIFF2LIP_ROOT_DIR_ENV = os.getenv("DIFF2LIP_ROOT_DIR")
DIFF2LIP_ROOT_DIR = os.path.abspath(DIFF2LIP_ROOT_DIR_ENV) if DIFF2LIP_ROOT_DIR_ENV else None

LIPSYNC_INFERENCE_SCRIPT_PATH_ENV = os.getenv("DIFF2LIP_INFERENCE_SCRIPT_PATH")
LIPSYNC_INFERENCE_SCRIPT_PATH = os.path.abspath(LIPSYNC_INFERENCE_SCRIPT_PATH_ENV) if LIPSYNC_INFERENCE_SCRIPT_PATH_ENV else None

LIPSYNC_CHECKPOINT_PATH_ENV = os.getenv("DIFF2LIP_CHECKPOINT_PATH")
LIPSYNC_CHECKPOINT_PATH = os.path.abspath(LIPSYNC_CHECKPOINT_PATH_ENV) if LIPSYNC_CHECKPOINT_PATH_ENV else None

LIPSYNC_CONFIG_PATH_ENV = os.getenv("DIFF2LIP_CONFIG_PATH") # Optional
LIPSYNC_CONFIG_PATH = os.path.abspath(LIPSYNC_CONFIG_PATH_ENV) if LIPSYNC_CONFIG_PATH_ENV else None

BASE_AVATAR_PATH_ENV = os.getenv("BASE_AVATAR_STILL_IMAGE_PATH") # This name might be a bit misleading now
BASE_AVATAR_PATH = os.path.abspath(BASE_AVATAR_PATH_ENV) if BASE_AVATAR_PATH_ENV else None

LIPSYNC_PYTHON_EXECUTABLE = os.getenv("LIPSYNC_PYTHON_EXECUTABLE", sys.executable)
DEVICE_FROM_ENV = os.getenv("DEVICE", "cuda")

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "amiAXapsDOAiHJqbsAZj")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama3-70b-8192")

try:
    from elevenlabs.client import AsyncElevenLabs
    ELEVENLABS_AVAILABLE = True
    logger.info("Successfully imported ElevenLabs client.")
except ImportError:
    AsyncElevenLabs = None
    ELEVENLABS_AVAILABLE = False
    logger.warning("ElevenLabs library not found. TTS will fail.")

whisper_stt_model = None
LIPSYNC_COMPONENT_READY = False
EFFECTIVE_DEVICE = None

def load_models():
    global whisper_stt_model, LIPSYNC_COMPONENT_READY, EFFECTIVE_DEVICE
    logger.info("--- Starting Model and Component Loading ---")

    if EFFECTIVE_DEVICE is None:
        if DEVICE_FROM_ENV.lower() == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA specified but torch.cuda.is_available() is False. Falling back to CPU.")
                EFFECTIVE_DEVICE = "cpu"
            else:
                logger.info("CUDA is available.")
                try:
                    current_device_idx = torch.cuda.current_device()
                    logger.info(f"Using CUDA device: {torch.cuda.get_device_name(current_device_idx)} (Index: {current_device_idx})")
                except Exception as gpu_err: logger.warning(f"Could not get CUDA device name: {gpu_err}.")
                EFFECTIVE_DEVICE = "cuda"
        else:
            logger.info(f"Device configured to: {DEVICE_FROM_ENV.upper()} in env. Using CPU.")
            EFFECTIVE_DEVICE = "cpu"
        logger.info(f"Effective device for models: {EFFECTIVE_DEVICE.upper()}")

    if WHISPER_MODEL_NAME:
        try:
            import whisper
            logger.info(f"Loading Whisper STT: {WHISPER_MODEL_NAME} onto {EFFECTIVE_DEVICE}...")
            whisper_stt_model = whisper.load_model(WHISPER_MODEL_NAME, device=EFFECTIVE_DEVICE)
            logger.info(f"Whisper STT model '{WHISPER_MODEL_NAME}' loaded.")
        except Exception as e: logger.error(f"Failed to load Whisper STT: {e}", exc_info=True); whisper_stt_model = None
    else: logger.error("WHISPER_MODEL_NAME not set.")

    if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not imported. TTS fails.")
    elif not ELEVENLABS_API_KEY: logger.warning("ELEVENLABS_API_KEY not found. TTS fails.")
    else: logger.info("ElevenLabs ready for TTS.")

    logger.info("--- Checking Diff2Lip Configuration ---")
    paths_ok = True
    for name, path_val in [
        ("Diff2Lip Root Dir", DIFF2LIP_ROOT_DIR), ("Diff2Lip Script", LIPSYNC_INFERENCE_SCRIPT_PATH),
        ("Diff2Lip Checkpoint", LIPSYNC_CHECKPOINT_PATH), ("Base Avatar", BASE_AVATAR_PATH),
    ]:
        if not path_val: logger.error(f"CRITICAL CONFIG: {name} path is not set or resolved."); paths_ok = False; continue
        if name == "Diff2Lip Root Dir" and not os.path.isdir(path_val): logger.error(f"{name} not a valid dir: '{path_val}'"); paths_ok = False
        elif name != "Diff2Lip Root Dir" and not os.path.exists(path_val): logger.error(f"{name} not found: '{path_val}'"); paths_ok = False
    
    if LIPSYNC_CONFIG_PATH and not os.path.exists(LIPSYNC_CONFIG_PATH):
        logger.warning(f"Diff2Lip Config Path ('{LIPSYNC_CONFIG_PATH}') set but file not found.")

    if paths_ok:
        logger.info("Diff2Lip components appear configured.")
        LIPSYNC_COMPONENT_READY = True
        if LIPSYNC_INFERENCE_SCRIPT_PATH and os.path.exists(LIPSYNC_INFERENCE_SCRIPT_PATH) and not os.access(LIPSYNC_INFERENCE_SCRIPT_PATH, os.X_OK) and sys.platform != "win32":
            logger.warning(f"Diff2Lip script {LIPSYNC_INFERENCE_SCRIPT_PATH} may not be executable. Setting.")
            try: os.chmod(LIPSYNC_INFERENCE_SCRIPT_PATH, 0o755)
            except Exception as perm_err: logger.error(f"Failed to set execute permission: {perm_err}")
    else: logger.error("Critical Diff2Lip paths invalid. Lipsync will fail."); LIPSYNC_COMPONENT_READY = False

    if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.warning("GROQ_API_KEY not found/empty. LLM fails.")
    else: logger.info("Groq API Key found.")
    logger.info("--- load_models() checks complete. ---")

async def transcribe_audio(audio_path: str) -> tuple[str | None, float | None, int]:
    start_time = time.time()
    if not whisper_stt_model: logger.error("Whisper STT model not loaded."); return None, None, 0
    if not os.path.exists(audio_path): logger.error(f"Audio for STT NOT exist: {audio_path}"); return None, None, int((time.time() - start_time) * 1000)
    try:
        logger.info(f"Transcribing: {audio_path} on {EFFECTIVE_DEVICE}")
        result = await asyncio.to_thread(whisper_stt_model.transcribe, audio_path, fp16=(EFFECTIVE_DEVICE.lower() == 'cuda'))
        text, confidence, latency = result['text'], None, int((time.time() - start_time) * 1000)
        logger.info(f"Whisper: '{text[:100]}...' Latency: {latency}ms")
        return text, confidence, latency
    except Exception as e: logger.error(f"Whisper STT Error: {e}", exc_info=True); return None, None, int((time.time() - start_time) * 1000)

async def query_llm(user_text: str, session_id: str | None = None) -> tuple[str | None, int]:
    start_time = time.time()
    if not GROQ_API_KEY or GROQ_API_KEY.isspace(): logger.error("Groq API key not set/empty."); return None, 0
    if not user_text: logger.warning("No text for LLM."); return None, 0
    try:
        logger.info(f"Querying Groq (model: {GROQ_MODEL_NAME}) for: '{user_text[:100]}...'")
        system_prompt = "आप एक सहायक AI वीडियो असिस्टेंट हैं। केवल हिंदी में देवनागरी लिपि का उपयोग करके उत्तर दें। अपने उत्तर संक्षिप्त और मैत्रीपूर्ण रखें।"
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
        client = groq.AsyncGroq(api_key=GROQ_API_KEY)
        response = await client.chat.completions.create(model=GROQ_MODEL_NAME, messages=messages, max_tokens=250)
        llm_response, latency = response.choices[0].message.content.strip(), int((time.time() - start_time) * 1000)
        logger.info(f"Groq response: '{llm_response[:100]}...' Latency: {latency}ms")
        return llm_response, latency
    except Exception as e: logger.error(f"Groq LLM Error: {e}", exc_info=True); return None, int((time.time() - start_time) * 1000)

async def generate_speech(text: str) -> tuple[str | None, int]:
    start_time = time.time()
    if not ELEVENLABS_AVAILABLE: logger.error("ElevenLabs lib not available."); return None, 0
    if not ELEVENLABS_API_KEY: logger.error("ElevenLabs API Key missing."); return None, 0
    if not text: logger.warning("No text for TTS."); return None, 0
    if AsyncElevenLabs is None: logger.error("AsyncElevenLabs client not imported."); return None, 0

    client = AsyncElevenLabs(api_key=ELEVENLABS_API_KEY)
    output_filename = f"tts_elevenlabs_{uuid.uuid4()}.mp3"
    if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"TTS Output dir '{OUTPUT_DIR}' invalid."); return None, 0
    output_path_tts = os.path.join(OUTPUT_DIR, output_filename)

    try:
        logger.info(f"Requesting speech from ElevenLabs for: '{text[:100]}...' Voice: {ELEVENLABS_VOICE_ID}")
        audio_stream_iterator = await client.generate(text=text, voice=ELEVENLABS_VOICE_ID, model="eleven_multilingual_v2")
        if audio_stream_iterator is None: logger.error("ElevenLabs client.generate() returned None."); return None, int((time.time() - start_time) * 1000)
        
        with open(output_path_tts, "wb") as f:
            async for chunk in audio_stream_iterator:
                if chunk: f.write(chunk)
        logger.info(f"Finished writing ElevenLabs stream to {output_path_tts}")
        
        latency = int((time.time() - start_time) * 1000)
        if not os.path.exists(output_path_tts) or os.path.getsize(output_path_tts) == 0:
             logger.error(f"ElevenLabs output file missing/empty: {output_path_tts}")
             if os.path.exists(output_path_tts): os.remove(output_path_tts)
             return None, latency
        logger.info(f"ElevenLabs speech saved: {output_path_tts} (Latency: {latency}ms)")
        return output_path_tts, latency
    except Exception as e:
        logger.error(f"ElevenLabs TTS Error: {e}", exc_info=True)
        if os.path.exists(output_path_tts) and os.path.getsize(output_path_tts) == 0:
            try: os.remove(output_path_tts)
            except OSError: pass
        return None, int((time.time() - start_time) * 1000)

def run_lipsync_inference_sync(cmd: list[str], cwd: str | None = None) -> bool:
    try:
        logger.info(f"Executing LipSync command: {' '.join(cmd)}")
        logger.info(f"Working directory for subprocess: {cwd if cwd else os.getcwd()}")
        process_env = os.environ.copy()
        if cwd and os.path.isdir(cwd):
            python_path_addition = os.path.abspath(cwd)
            if "PYTHONPATH" in process_env and process_env["PYTHONPATH"]:
                process_env["PYTHONPATH"] = f"{python_path_addition}{os.pathsep}{process_env['PYTHONPATH']}"
            else: process_env["PYTHONPATH"] = python_path_addition
            logger.info(f"Subprocess PYTHONPATH modified with: {python_path_addition}")
        elif cwd: logger.error(f"Provided CWD ('{cwd}') invalid. Using default CWD."); cwd = None
        else: logger.info(f"Subprocess PYTHONPATH (unchanged): {process_env.get('PYTHONPATH', 'Not set')}")

        process = subprocess.run(
            cmd, check=False, capture_output=True, text=True, encoding='utf-8', cwd=cwd, env=process_env
        )
        if process.stdout: logger.info(f"LipSync subprocess STDOUT:\n{process.stdout.strip()}")
        if process.stderr: logger.warning(f"LipSync subprocess STDERR:\n{process.stderr.strip()}")
        if process.returncode == 0: logger.info("LipSync subprocess OK (exit 0)."); return True
        else: logger.error(f"LipSync subprocess FAILED (exit {process.returncode})."); return False
    except FileNotFoundError: logger.error(f"Lipsync Error: Cmd/script not found. Exec: '{cmd[0]}', Script: '{cmd[1] if len(cmd)>1 else 'N/A'}'"); return False
    except subprocess.TimeoutExpired: logger.error("LipSync subprocess timed out."); return False
    except Exception as e: logger.error(f"Unexpected error in LipSync subprocess: {e}", exc_info=True); return False

async def generate_lipsync(audio_path: str) -> tuple[str | None, int]:
    start_time = time.time()
    model_name = "Diff2Lip"
    if not LIPSYNC_COMPONENT_READY: logger.error(f"{model_name} component not ready."); return None, 0
    
    abs_audio_path = os.path.abspath(audio_path)
    if not os.path.exists(abs_audio_path): logger.error(f"Lipsync audio path '{abs_audio_path}' invalid."); return None, 0
    if not OUTPUT_DIR or not os.path.isdir(OUTPUT_DIR): logger.error(f"Lipsync Output dir '{OUTPUT_DIR}' invalid."); return None, 0

    if not all([LIPSYNC_INFERENCE_SCRIPT_PATH, LIPSYNC_CHECKPOINT_PATH, BASE_AVATAR_PATH, DIFF2LIP_ROOT_DIR]):
        logger.error("Lipsync critical paths not set in env (script, checkpoint, avatar, root_dir)."); return None, 0

    output_video_filename = f"lipsync_{model_name.lower().replace(' ', '_')}_{uuid.uuid4()}.mp4"
    output_path_abs = os.path.abspath(os.path.join(OUTPUT_DIR, output_video_filename))

    effective_avatar_path = BASE_AVATAR_PATH 
    temp_avatar_image_path = None 

    # Determine avatar type and process if necessary
    is_image_avatar = BASE_AVATAR_PATH.lower().endswith((".png", ".jpg", ".jpeg"))
    is_gif_avatar = BASE_AVATAR_PATH.lower().endswith(".gif")
    is_video_avatar = BASE_AVATAR_PATH.lower().endswith((".mp4", ".mov", ".avi", ".mkv")) # Add more video extensions if needed

    if is_gif_avatar: # GIFs are treated as still images (using their first frame)
        logger.info(f"Base avatar is a GIF: {BASE_AVATAR_PATH}. Extracting first frame using Pillow.")
        try:
            with Image.open(BASE_AVATAR_PATH) as img:
                img.seek(0) 
                if img.mode != 'RGB': img = img.convert('RGB')
                temp_avatar_filename = f"temp_avatar_first_frame_{uuid.uuid4()}.png"
                temp_avatar_image_path = os.path.join(OUTPUT_DIR, temp_avatar_filename)
                img.save(temp_avatar_image_path, "PNG")
                effective_avatar_path = temp_avatar_image_path
                logger.info(f"Successfully extracted first frame from GIF to: {effective_avatar_path}")
        except FileNotFoundError:
            logger.error(f"GIF file not found: {BASE_AVATAR_PATH}. Using original path.")
            effective_avatar_path = BASE_AVATAR_PATH 
        except Exception as e:
            logger.error(f"Error extracting first frame from GIF avatar: {e}. Using original path {BASE_AVATAR_PATH}.")
            if temp_avatar_image_path and os.path.exists(temp_avatar_image_path):
                 try: os.remove(temp_avatar_image_path)
                 except OSError: pass
            temp_avatar_image_path = None
            effective_avatar_path = BASE_AVATAR_PATH 
            
    elif is_video_avatar:
        # If BASE_AVATAR_PATH is a video, we pass it directly to preserve motion.
        # generate.py's load_video_frames will handle extracting all its frames.
        logger.info(f"Base avatar is a video: {BASE_AVATAR_PATH}. Passing video path directly to preserve motion.")
        effective_avatar_path = BASE_AVATAR_PATH 
        # No temporary image is created or needed for this case.
        temp_avatar_image_path = None # Ensure this is None

    elif is_image_avatar:
        logger.info(f"Base avatar is a standard image: {BASE_AVATAR_PATH}")
        effective_avatar_path = BASE_AVATAR_PATH
    else:
        logger.warning(f"Base avatar path {BASE_AVATAR_PATH} is of an unhandled type for special first-frame processing. Using path as is.")
        effective_avatar_path = BASE_AVATAR_PATH


    cmd = [
        LIPSYNC_PYTHON_EXECUTABLE,
        LIPSYNC_INFERENCE_SCRIPT_PATH,
        "--generate_from_filelist", "0", "--is_voxceleb2", "False",
        "--video_path", effective_avatar_path, 
        "--audio_path", abs_audio_path,
        "--out_path", output_path_abs,
        "--save_orig", "False", "--face_det_batch_size", "2", # Reduced from 64, as per Colab
        "--pads",  "10,25,10,10", # Example: T,B,L,R - Tune this! # "15,30,15,15", "10,25,10,10" , "0,0,0,0"
        "--model_path", LIPSYNC_CHECKPOINT_PATH,
        "--attention_resolutions", "32,16,8", "--class_cond", "False",
        "--learn_sigma", "True", "--num_channels", "128",
        "--num_head_channels", "64", "--num_res_blocks", "2",
        "--resblock_updown", "True", "--use_fp16", "True", # Changed to True, as per Colab
        "--use_scale_shift_norm", "False", "--predict_xstart", "False",
        "--diffusion_steps", "1000", "--noise_schedule", "linear",
        "--rescale_timesteps", "False", "--sampling_seed", "7",
        "--sampling_input_type", "gt", "--sampling_ref_type", "gt",
        "--timestep_respacing", "ddim25", "--use_ddim", "True",
        "--nframes", "5", "--nrefer", "1", "--image_size", "128",
        "--sampling_batch_size", "2", # This is B_outer, should be small (1 or 2 typically)
        "--face_hide_percentage", "0.4", # Example: Tune this! (0.0 to 1.0)
        "--use_ref", "True", "--use_audio", "True", "--audio_as_style", "True",
    ]
    if LIPSYNC_CONFIG_PATH and os.path.exists(LIPSYNC_CONFIG_PATH):
        cmd.extend(["--config", LIPSYNC_CONFIG_PATH]); logger.info(f"Using {model_name} config: {LIPSYNC_CONFIG_PATH}")

    logger.info(f"Preparing {model_name} lipsync. Executing with avatar: {effective_avatar_path}")
    effective_cwd = DIFF2LIP_ROOT_DIR if DIFF2LIP_ROOT_DIR and os.path.isdir(DIFF2LIP_ROOT_DIR) else None
    if not effective_cwd: logger.warning(f"DIFF2LIP_ROOT_DIR ('{DIFF2LIP_ROOT_DIR}') invalid. Using default CWD.")
    logger.info(f"Subprocess CWD for {model_name}: {effective_cwd if effective_cwd else os.getcwd()}")

    success = await asyncio.to_thread(run_lipsync_inference_sync, cmd, cwd=effective_cwd)
    latency = int((time.time() - start_time) * 1000)

    if temp_avatar_image_path and os.path.exists(temp_avatar_image_path): # Only try to remove if it was created
        try:
            os.remove(temp_avatar_image_path)
            logger.info(f"Removed temporary avatar frame: {temp_avatar_image_path}")
        except OSError as e:
            logger.warning(f"Could not remove temporary avatar frame {temp_avatar_image_path}: {e}")
    
    if not success:
        logger.error(f"{model_name} generation FAILED (subprocess error).")
        if os.path.exists(output_path_abs):
            try: 
                os.remove(output_path_abs)
                logger.info(f"Removed failed output video: {output_path_abs}")
            except OSError as e_rem_fail: 
                logger.warning(f"Could not remove failed output video {output_path_abs}: {e_rem_fail}")
        return None, latency
    
    if not os.path.exists(output_path_abs):
        logger.error(f"{model_name} subprocess OK but output NOT FOUND: {output_path_abs}")
        return None, latency
    elif os.path.getsize(output_path_abs) == 0:
        logger.error(f"{model_name} subprocess OK but output IS EMPTY: {output_path_abs}")
        try: 
            os.remove(output_path_abs)
            logger.info(f"Removed empty output video: {output_path_abs}")
        except OSError as e_rem_empty: 
            logger.warning(f"Could not remove empty output video {output_path_abs}: {e_rem_empty}")
        return None, latency

    logger.info(f"{model_name} video generated: {output_path_abs} in {latency}ms")
    return output_path_abs, latency

# --- Main block for direct testing (if __name__ == "__main__") ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG) 
    logger_main_test = logging.getLogger("services_direct_test")
    logger_main_test.info("Running services.py directly for testing...")

    if not load_dotenv():
        logger_main_test.info("No .env found or python-dotenv not installed for direct run.")

    async def main_test_pipeline():
        logger_main_test.info("--- Starting Test Pipeline (Direct Run) ---")
        
        global OUTPUT_DIR, DIFF2LIP_ROOT_DIR, LIPSYNC_INFERENCE_SCRIPT_PATH, LIPSYNC_CHECKPOINT_PATH, BASE_AVATAR_PATH
        global ELEVENLABS_API_KEY, LIPSYNC_PYTHON_EXECUTABLE

        OUTPUT_DIR_ENV_TEST = os.getenv("OUTPUT_DIR", "./test_output_services/") # Changed default for clarity
        try:
            os.makedirs(OUTPUT_DIR_ENV_TEST, exist_ok=True)
            OUTPUT_DIR = os.path.abspath(OUTPUT_DIR_ENV_TEST)
        except OSError: OUTPUT_DIR = os.path.abspath(".")
        logger_main_test.info(f"Test OUTPUT_DIR: {OUTPUT_DIR}")

        DIFF2LIP_ROOT_DIR_ENV_TEST = os.getenv("DIFF2LIP_ROOT_DIR")
        DIFF2LIP_ROOT_DIR = os.path.abspath(DIFF2LIP_ROOT_DIR_ENV_TEST) if DIFF2LIP_ROOT_DIR_ENV_TEST else None

        LIPSYNC_INFERENCE_SCRIPT_PATH_ENV_TEST = os.getenv("DIFF2LIP_INFERENCE_SCRIPT_PATH")
        LIPSYNC_INFERENCE_SCRIPT_PATH = os.path.abspath(LIPSYNC_INFERENCE_SCRIPT_PATH_ENV_TEST) if LIPSYNC_INFERENCE_SCRIPT_PATH_ENV_TEST else None
        
        LIPSYNC_CHECKPOINT_PATH_ENV_TEST = os.getenv("DIFF2LIP_CHECKPOINT_PATH")
        LIPSYNC_CHECKPOINT_PATH = os.path.abspath(LIPSYNC_CHECKPOINT_PATH_ENV_TEST) if LIPSYNC_CHECKPOINT_PATH_ENV_TEST else None

        BASE_AVATAR_PATH_ENV_TEST = os.getenv("BASE_AVATAR_STILL_IMAGE_PATH")
        BASE_AVATAR_PATH = os.path.abspath(BASE_AVATAR_PATH_ENV_TEST) if BASE_AVATAR_PATH_ENV_TEST else None
        
        LIPSYNC_PYTHON_EXECUTABLE = os.getenv("LIPSYNC_PYTHON_EXECUTABLE", sys.executable)
        ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

        load_models() 

        if not BASE_AVATAR_PATH or not os.path.exists(BASE_AVATAR_PATH):
            logger_main_test.error(f"BASE_AVATAR_STILL_IMAGE_PATH ('{BASE_AVATAR_PATH}') not set or file not found. Cannot run test.")
            return

        if not ELEVENLABS_AVAILABLE or not ELEVENLABS_API_KEY: 
            logger_main_test.error("ElevenLabs unavailable or API Key missing. Cannot run TTS part of test.")
            return
        
        text_for_tts = "Hello, this is a test for Diff2Lip using Eleven Labs. We are testing with a video input to preserve motion."
        logger_main_test.info(f"Test TTS text: {text_for_tts}")
        tts_output_path, tts_latency = await generate_speech(text_for_tts)
        
        if tts_output_path:
            logger_main_test.info(f"TTS successful: {tts_output_path}, Latency: {tts_latency}ms")
            if not LIPSYNC_COMPONENT_READY: 
                logger_main_test.error("Diff2Lip components not ready after load_models. Cannot run lipsync.")
                return
            
            logger_main_test.info(f"Attempting lipsync with audio: {tts_output_path} and avatar: {BASE_AVATAR_PATH}")
            video_output_path, lipsync_latency = await generate_lipsync(tts_output_path)
            
            if video_output_path: 
                logger_main_test.info(f"Diff2Lip successful: {video_output_path}, Latency: {lipsync_latency}ms")
            else: 
                logger_main_test.error("Diff2Lip generation failed.")
        else: 
            logger_main_test.error("TTS generation failed.")
        logger_main_test.info("--- Test Pipeline Complete (Direct Run) ---")

    try:
        asyncio.run(main_test_pipeline())
    except RuntimeError as e_run:
        if "asyncio.run() cannot be called from a running event loop" in str(e_run):
            logger_main_test.info("If in Colab/Jupyter, call 'await main_test_pipeline()' in a cell.")
        else: logger_main_test.error(f"Runtime error during test: {e_run}", exc_info=True)
    except Exception as e_test_main:
        logger_main_test.error(f"An unexpected error occurred in the test pipeline: {e_test_main}", exc_info=True)
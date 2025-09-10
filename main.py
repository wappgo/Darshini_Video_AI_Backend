import os # <--- Ensure os is imported
import time
import uuid
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from bson import ObjectId # Import ObjectId

# Import models - ProcessResponse now expects string ID
from models import TextInput, ProcessResponse, HealthCheckResponse

# Import MongoDB functions
from database_mongo import connect_db, close_db, log_interaction_start, update_interaction, client as db_client # Use client to check connection
# Import services
from services import (
    load_models,
    transcribe_audio,
    query_llm,
    generate_speech,
    generate_lipsync,
    OUTPUT_DIR,
    whisper_stt_model)

load_dotenv()

# Configure logging basics (adjust level as needed, e.g., logging.DEBUG)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Application Lifecycle ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Application startup...")
    connect_db() # Connects and initializes DB sync part
    load_models()
    yield
    # Shutdown
    logger.info("Application shutdown...")
    close_db()

app = FastAPI(lifespan=lifespan, title="AI Video Assistant API (MongoDB)")

# --- Helper Function (Updated to handle ObjectId) ---
async def process_interaction_flow(
    interaction_id: ObjectId, # Expect ObjectId here
    background_tasks: BackgroundTasks,
    audio_file: UploadFile | None = None,
    input_text: str | None = None,
    session_id: str | None = None,
):
    """Handles the core STT -> LLM -> TTS -> LipSync flow using MongoDB ObjectId."""
    update_data = {}
    start_overall_time = time.time()
    audio_path = None
    transcribed_text = input_text
    stt_latency = 0
    stt_confidence = None

    try:
        # 1. STT (if audio provided)
        if audio_file:
            if not audio_file.filename:
                 logger.warning("Received audio upload without a filename.")
                 # Sanitize or generate a filename if needed
                 safe_filename = "unknown_audio.tmp"
            else:
                 # Basic sanitization (consider more robust library if needed)
                 safe_filename = "".join(c for c in audio_file.filename if c.isalnum() or c in ('.', '_', '-')).strip()
                 if not safe_filename: safe_filename = "audio_upload.tmp"

            temp_audio_filename = f"input_{uuid.uuid4()}_{safe_filename}"
            audio_path = os.path.join(OUTPUT_DIR, temp_audio_filename)

            # --- ADDED TRY/EXCEPT AROUND FILE SAVE ---
            try:
                with open(audio_path, "wb") as buffer:
                    buffer.write(await audio_file.read())
                logger.info(f"Audio file saved temporarily to: {audio_path}")

                # --- ADDED FILE EXISTENCE CHECK (POST-SAVE) ---
                if os.path.exists(audio_path):
                    logger.info(f"Confirmed temporary file exists after saving: {audio_path}")
                else:
                    logger.error(f"!!! Temporary file DOES NOT exist after saving: {audio_path} !!!")
                    # Raise immediately if saving failed detection
                    raise IOError(f"Failed to save uploaded file to {audio_path}")
                # --- END ADDED CHECK ---

            except Exception as save_err:
                 logger.error(f"Error saving uploaded file to {audio_path}: {save_err}", exc_info=True)
                 # Ensure interaction is marked as failed in DB
                 background_tasks.add_task(
                     update_interaction, interaction_id, status='failed', error_message=f"Failed to save audio: {save_err}"
                 )
                 raise HTTPException(status_code=500, detail=f"Failed to save uploaded audio file.")
            # --- END TRY/EXCEPT AROUND FILE SAVE ---

            # Call transcription
            transcribed_text, stt_confidence, stt_latency = await transcribe_audio(audio_path)
            update_data['latency_stt_ms'] = stt_latency

            # --- ADDED CHECK FOR TRANSCRIPTION FAILURE ---
            if transcribed_text is None:
                logger.error(f"Speech-to-Text (transcribe_audio) returned None for {audio_path}.")
                # Log failure in DB before raising HTTP Exception
                background_tasks.add_task(
                    update_interaction, interaction_id, status='failed', error_message="STT returned None"
                )
                raise HTTPException(status_code=500, detail="Speech-to-Text failed")
            # --- END ADDED CHECK ---

            update_data['user_input_text'] = transcribed_text
            update_data['stt_confidence'] = stt_confidence
            # --- ADDED LOG SNIPPET ---
            logger.info(f"STT completed in {stt_latency}ms. Text: {transcribed_text[:50]}...")
            # --- END ADDED LOG ---

        elif input_text:
             update_data['user_input_text'] = input_text
             logger.info("Processing text input directly.")
        else:
            # Log failure in DB before raising HTTP Exception
            background_tasks.add_task(
                update_interaction, interaction_id, status='failed', error_message="No audio or text input"
            )
            raise HTTPException(status_code=400, detail="No audio or text input provided")

        # Update DB (using background task) - Initial update with input
        background_tasks.add_task(update_interaction, interaction_id, **update_data)

        # 2. LLM Query
        llm_response, llm_latency = await query_llm(transcribed_text, session_id)
        update_data['latency_llm_ms'] = llm_latency
        if llm_response is None:
            # Log failure in DB before raising HTTP Exception
            background_tasks.add_task(
                update_interaction, interaction_id, status='failed', error_message="LLM query failed"
            )
            raise HTTPException(status_code=500, detail="Language Model query failed")
        update_data['llm_response_text'] = llm_response
        background_tasks.add_task(update_interaction, interaction_id, llm_response_text=llm_response, latency_llm_ms=llm_latency)
        logger.info(f"LLM completed in {llm_latency}ms")

        # 3. TTS Generation
        generated_audio_path, tts_latency = await generate_speech(llm_response)
        update_data['latency_tts_ms'] = tts_latency
        if generated_audio_path is None:
             # Log failure in DB before raising HTTP Exception
            background_tasks.add_task(
                update_interaction, interaction_id, status='failed', error_message="TTS generation failed"
            )
            raise HTTPException(status_code=500, detail="Text-to-Speech generation failed")
        update_data['generated_audio_path'] = generated_audio_path
        background_tasks.add_task(update_interaction, interaction_id, generated_audio_path=generated_audio_path, latency_tts_ms=tts_latency)
        logger.info(f"TTS completed in {tts_latency}ms")

        # 4. Lip Sync Generation
        generated_video_path, lipsync_latency = await generate_lipsync(generated_audio_path)
        update_data['latency_lipsync_ms'] = lipsync_latency
        if generated_video_path is None:
            logger.error("Lipsync generation failed, proceeding without video.")
            update_data['status'] = 'completed_audio_only'
            update_data['error_message'] = 'Lipsync failed'
        else:
            update_data['generated_video_path'] = generated_video_path
            update_data['status'] = 'completed'
            logger.info(f"LipSync completed in {lipsync_latency}ms")

        # Final update
        # Use specific update keys instead of splatting potentially large update_data again
        final_update_payload = {
            'status': update_data.get('status', 'completed'),
            'generated_video_path': update_data.get('generated_video_path'),
            'error_message': update_data.get('error_message'),
            'latency_lipsync_ms': update_data.get('latency_lipsync_ms'),
            'timestamp_end': 'NOW()' # Let DB handle this ideally, or set datetime.utcnow() here
        }
        background_tasks.add_task(update_interaction, interaction_id, **final_update_payload)


        total_time = time.time() - start_overall_time
        logger.info(f"Interaction {interaction_id} processed successfully in {total_time:.2f}s.")

        # Return response with stringified ObjectId
        return ProcessResponse(
            interaction_id=str(interaction_id), # Convert ObjectId to string
            status=update_data.get('status', 'completed'),
            message="Interaction processed successfully." if update_data.get('status') == 'completed' else "Interaction completed with issues.",
            transcribed_text=transcribed_text if audio_file else None, # Only return if audio was input
            llm_response=llm_response,
            audio_output_path=generated_audio_path,
            video_output_path=update_data.get('generated_video_path'),
        )

    except Exception as e:
        logger.error(f"Error processing interaction {interaction_id}: {e}", exc_info=True)
        error_message = f"Failed processing interaction: {type(e).__name__} - {e}"
        # Ensure failure is logged even if background task hasn't run yet
        # Make sure this doesn't run if already handled above (e.g., STT fail)
        if interaction_id: # Check if ID exists before attempting update
            background_tasks.add_task(
                update_interaction,
                interaction_id,
                status='failed',
                error_message=error_message
            )
        if isinstance(e, HTTPException):
             raise e # Re-raise specific HTTP errors
        else:
             # Return a generic 500 for unexpected errors
             raise HTTPException(status_code=500, detail=error_message)

    finally:
         if audio_path and os.path.exists(audio_path):
              try:
                  # Schedule cleanup using background task to avoid blocking
                  background_tasks.add_task(os.remove, audio_path)
                  logger.info(f"Scheduled cleanup for temporary file: {audio_path}")
              except Exception as cleanup_error:
                  logger.error(f"Failed to schedule cleanup for {audio_path}: {cleanup_error}")

# --- API Endpoints ---

@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Checks the status of the API and its dependencies."""
    db_connected = False
    if db_client:
        try:
            # Use ismaster or ping command for connection check
            await db_client.admin.command('ping') # Preferred over ismaster
            db_connected = True
            logger.info("MongoDB connection check successful.")
        except Exception as e:
            logger.error(f"MongoDB connection check failed: {e}")
            db_connected = False

    return HealthCheckResponse(
        database_connected=db_connected,
        whisper_loaded=whisper_model is not None,
        tts_loaded=tts_model is not None,
        lipsync_loaded=wav2lip_model is not None, # Checks placeholder
    )

@app.post("/process_audio", response_model=ProcessResponse)
async def process_audio_endpoint(
    background_tasks: BackgroundTasks,
    session_id: str | None = None,
    audio_file: UploadFile = File(...)
):
    """ Accepts audio, processes full pipeline (STT -> LLM -> TTS -> LipSync). """
    if not audio_file:
        raise HTTPException(status_code=400, detail="No audio file provided.")
    logger.info(f"Received audio processing request. File: {audio_file.filename}, Session: {session_id}")

    interaction_id = await log_interaction_start(session_id=session_id)
    if interaction_id is None:
        raise HTTPException(status_code=500, detail="Failed to log interaction start in database")

    # Pass ObjectId to the flow
    return await process_interaction_flow(
        interaction_id=interaction_id,
        background_tasks=background_tasks,
        audio_file=audio_file,
        session_id=session_id,
    )

@app.post("/process_text", response_model=ProcessResponse)
async def process_text_endpoint(
    payload: TextInput,
    background_tasks: BackgroundTasks,
):
    """ Accepts text, processes pipeline (LLM -> TTS -> LipSync). """
    if not payload or not payload.text:
         raise HTTPException(status_code=400, detail="No text provided in payload.")
    logger.info(f"Received text processing request. Text: {payload.text[:50]}..., Session: {payload.session_id}")

    interaction_id = await log_interaction_start(session_id=payload.session_id)
    if interaction_id is None:
        raise HTTPException(status_code=500, detail="Failed to log interaction start in database")

    # Pass ObjectId to the flow
    return await process_interaction_flow(
        interaction_id=interaction_id,
        background_tasks=background_tasks,
        input_text=payload.text,
        session_id=payload.session_id,
    )

# Optional: Endpoint to serve files (add security checks if used)
# from fastapi.responses import FileResponse
# import pathlib
# @app.get("/output/{filename}")
# async def get_output_file(filename: str):
#     # WARNING: Basic example. Add validation/security checks!
#     # - Ensure filename doesn't contain '..' or slashes
#     # - Check if file exists within the allowed OUTPUT_DIR
#     # - Potentially check user permissions if needed
#     safe_filename = os.path.basename(filename) # Basic protection
#     file_path = pathlib.Path(OUTPUT_DIR) / safe_filename
#     if ".." in safe_filename or "/" in safe_filename or "\\" in safe_filename:
#          raise HTTPException(status_code=400, detail="Invalid filename.")
#     if not file_path.is_file():
#          raise HTTPException(status_code=404, detail="File not found.")
#     return FileResponse(path=file_path)


# --- Run the server ---
if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Uvicorn server...")
    # Use workers=1 for simplicity with these models unless you profile carefully
    # Reload=True is great for development, disable in production
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, workers=1)
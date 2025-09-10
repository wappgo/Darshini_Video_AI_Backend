# Dockerfile (Modified)

# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED 1 \
    PIP_NO_CACHE_DIR=off \
    PIP_DISABLE_PIP_VERSION_CHECK=on \
    PIP_DEFAULT_TIMEOUT=100 \
    # Set Coqui TTS cache directory inside the container
    TTS_HOME=/app/.tts_cache \
    # Set path for site-packages (adjust Python version if needed)
    PYTHON_SITE_PACKAGES=/usr/local/lib/python3.11/site-packages

# Set the working directory in the container
WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    python3-dev \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Copy only the requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# --- Apply Patch to Coqui TTS io.py ---
# Keep this patch as it's needed for runtime loading too
RUN sed -i "/else:/,/with fsspec.open/ s|return torch.load(f, map_location=map_location, \*\*kwargs)|return torch.load(f, map_location=map_location, weights_only=False, \*\*kwargs)|" ${PYTHON_SITE_PACKAGES}/TTS/utils/io.py || echo 'TTS io.py patch command executed (may have failed if pattern not found).'

# Copy the rest of the application code, models, data, etc.
# This includes the accept_xtts_license.py script, but we WON'T run it here.
COPY . .

# Create output, temp, and cache directories required by the app/scripts
# Ensure the cache directory defined by TTS_HOME exists
RUN mkdir -p /app/output /app/temp /app/.tts_cache

# --- REMOVE THE LICENSE ACCEPTANCE SCRIPT EXECUTION FROM BUILD ---
# RUN python accept_xtts_license.py  # <<< DELETE THIS LINE

# Inform Docker that the container listens on port 8000
EXPOSE 8000

# Define the command to run the application using Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
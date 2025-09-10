# Diff2Lip - Based Video AI Voice assistant 

**Diff2Lip** is a deep learning project that generates realistic lip-synced videos from input audio and a target video/image.

---

## Features

- Takes an input video or image.
- Takes an input audio file.
- Generates a video where the lips of the subject match the audio.
- Works with pre-trained models for quick inference.

---

## Setup Instructions

1. **Clone the repository**  

```bash
git clone  https://github.com/soumik-kanad/diff2lip.git
cd diff2lip

Download Pre-trained Models

Make sure to download the required Diff2Lip models and place them in the appropriate folder (e.g., weights/).


install requirements.txt file 

Commands to run:

uvicorn main:app --host 0.0.0.0 --port 8000 --reload



Notes

Ensure you have enough GPU memory if processing videos.

The output quality depends on input resolution and audio clarity.

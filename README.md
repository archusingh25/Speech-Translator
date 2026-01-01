# Offline Speech-to-Text Translator (POC)

A proof-of-concept application for offline speech-to-text translation that converts local language audio to English or Hindi text using Whisper and local translation models.

## Features

- **Offline Operation**: Works completely offline without cloud dependencies
- **Speech-to-Text**: Uses OpenAI Whisper for accurate speech recognition
- **Translation**: Translates detected language to English or Hindi
- **REST API**: FastAPI-based API for easy integration
- **Multiple Language Support**: Supports various input languages (detected automatically)

## Tech Stack

- **Whisper**: OpenAI's Whisper model for speech-to-text
- **PyTorch**: Deep learning framework
- **FastAPI**: Modern web framework for building APIs
- **Transformers**: Hugging Face transformers for translation models

## Installation

1. Install Python 3.8 or higher

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. The application will automatically download required models on first run:
   - Whisper model (base or small recommended for faster performance)
   - Translation models (Helsinki-NLP for multilingual translation)

## Usage

### Start the API Server

```bash
python app.py
```

The server will start on `http://localhost:8000`

### API Endpoints

#### 1. Health Check
```
GET /health
```

#### 2. Translate Speech
```
POST /translate
```

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body:
  - `audio`: Audio file (wav, mp3, m4a, etc.)
  - `target_language`: "english" or "hindi" (default: "english")

**Response:**
```json
{
  "original_text": "Detected text in source language",
  "translated_text": "Translated text in target language",
  "source_language": "auto-detected language",
  "target_language": "english"
}
```

### Example using curl

```bash
curl -X POST "http://localhost:8000/translate" \
  -F "audio=@your_audio_file.wav" \
  -F "target_language=english"
```

### Example using Python

```python
import requests

url = "http://localhost:8000/translate"
files = {"audio": open("audio.wav", "rb")}
data = {"target_language": "english"}

response = requests.post(url, files=files, data=data)
print(response.json())
```

## Project Structure

```
Speech-Translator/
├── app.py                 # FastAPI application
├── speech_to_text.py      # Whisper STT module
├── translator.py          # Translation module
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Notes

- First run will download models (may take time and disk space)
- Recommended Whisper model: "base" for balance of speed/accuracy
- Translation models use Helsinki-NLP multilingual models
- Audio files are processed in memory (consider file size limits)
- For production use, consider optimizing model loading and caching

## License

Proof of Concept - For demonstration purposes


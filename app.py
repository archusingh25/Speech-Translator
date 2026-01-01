"""
FastAPI application for offline Speech-to-Text Translation
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from speech_to_text import SpeechToText
from translator import Translator
import logging
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize app
app = FastAPI(
    title="Offline Speech-to-Text Translator",
    description="POC for offline speech translation using Whisper and local models",
    version="1.0.0"
)

# Initialize models (lazy loading)
stt_model = None
translator_model = None


def get_stt_model():
    """Get or initialize STT model"""
    global stt_model
    if stt_model is None:
        stt_model = SpeechToText(model_size="base")  # Use 'base' for balance
    return stt_model


def get_translator():
    """Get or initialize translator"""
    global translator_model
    if translator_model is None:
        translator_model = Translator()
    return translator_model


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Offline Speech-to-Text Translator API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "translate": "/translate"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": {
            "stt": stt_model is not None,
            "translator": translator_model is not None
        }
    }


@app.post("/translate")
async def translate_audio(
    audio: UploadFile = File(..., description="Audio file (wav, mp3, m4a, etc.)"),
    target_language: str = Form("english", description="Target language: 'english' or 'hindi'")
):
    """
    Translate speech audio to target language
    
    - **audio**: Audio file to transcribe and translate
    - **target_language**: Target language (english or hindi)
    
    Returns transcribed and translated text
    """
    try:
        # Validate target language
        target_language = target_language.lower()
        if target_language not in ["english", "hindi"]:
            raise HTTPException(
                status_code=400,
                detail="target_language must be 'english' or 'hindi'"
            )
        
        logger.info(f"Processing audio file: {audio.filename}")
        logger.info(f"Target language: {target_language}")
        
        # Read audio file
        audio_bytes = await audio.read()
        
        if len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty audio file")
        
        # Get file extension for format detection
        file_extension = audio.filename.split('.')[-1].lower() if audio.filename else "wav"
        
        # Step 1: Speech to Text
        logger.info("Starting speech-to-text conversion...")
        stt = get_stt_model()
        stt_result = stt.transcribe_from_bytes(audio_bytes, audio_format=file_extension)
        
        original_text = stt_result["text"]
        detected_language = stt_result["language"]
        
        if not original_text:
            raise HTTPException(status_code=400, detail="No speech detected in audio")
        
        # Step 2: Translation
        logger.info(f"Translating to {target_language}...")
        translator = get_translator()
        translated_text = translator.translate(
            original_text,
            target_language=target_language,
            source_language_code=detected_language
        )
        
        logger.info("Translation completed successfully")
        
        return JSONResponse(content={
            "original_text": original_text,
            "translated_text": translated_text,
            "source_language": detected_language,
            "target_language": target_language,
            "status": "success"
        })
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing request: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


if __name__ == "__main__":
    logger.info("Starting Offline Speech-to-Text Translator API...")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


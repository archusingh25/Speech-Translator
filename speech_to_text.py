"""
Speech-to-Text module using OpenAI Whisper
"""
import whisper
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpeechToText:
    """Wrapper for Whisper speech-to-text model"""
    
    def __init__(self, model_size="base"):
        """
        Initialize Whisper model
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
                       'base' is recommended for balance of speed and accuracy
        """
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model (downloads on first run)"""
        logger.info(f"Loading Whisper model: {self.model_size}")
        try:
            self.model = whisper.load_model(self.model_size)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def transcribe(self, audio_path):
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio file or audio array
            
        Returns:
            dict with 'text' and 'language' keys
        """
        if self.model is None:
            self._load_model()
        
        logger.info(f"Transcribing audio: {audio_path}")
        try:
            result = self.model.transcribe(audio_path)
            text = result["text"].strip()
            language = result["language"]
            
            logger.info(f"Detected language: {language}")
            logger.info(f"Transcribed text: {text}")
            
            return {
                "text": text,
                "language": language
            }
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            raise
    
    def transcribe_from_bytes(self, audio_bytes, audio_format="wav"):
        """
        Transcribe audio from bytes
        
        Args:
            audio_bytes: Audio data as bytes
            audio_format: Format of audio (wav, mp3, etc.)
            
        Returns:
            dict with 'text' and 'language' keys
        """
        import tempfile
        import os
        
        # Save bytes to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{audio_format}") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name
        
        try:
            result = self.transcribe(tmp_path)
            return result
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


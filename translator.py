"""
Offline Translation module using Hugging Face Transformers
"""
from transformers import MarianMTModel, MarianTokenizer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Translator:
    """Offline translator using MarianMT models"""
    
    # Mapping of language codes to model names
    # Using Helsinki-NLP models for multilingual translation
    MODEL_MAP = {
        "english": "Helsinki-NLP/opus-mt-mul-en",  # Multiple languages to English
        "hindi": "Helsinki-NLP/opus-mt-en-hi",     # English to Hindi (we'll chain if needed)
    }
    
    def __init__(self):
        """Initialize translator (lazy loading)"""
        self.models = {}
        self.tokenizers = {}
        logger.info("Translator initialized (models will load on first use)")
    
    def _get_model(self, target_language):
        """
        Load translation model for target language
        
        Args:
            target_language: Target language ("english" or "hindi")
        """
        if target_language not in self.models:
            model_name = self.MODEL_MAP.get(target_language)
            if not model_name:
                raise ValueError(f"Unsupported target language: {target_language}")
            
            logger.info(f"Loading translation model: {model_name}")
            try:
                self.tokenizers[target_language] = MarianTokenizer.from_pretrained(model_name)
                self.models[target_language] = MarianMTModel.from_pretrained(model_name)
                logger.info(f"Model loaded: {model_name}")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                raise
        
        return self.models[target_language], self.tokenizers[target_language]
    
    def translate_to_english(self, text, source_language_code=None):
        """
        Translate text to English
        
        Args:
            text: Source text
            source_language_code: Optional language code (if known)
            
        Returns:
            Translated text in English
        """
        model, tokenizer = self._get_model("english")
        
        # Prepare input text
        # For multilingual model, we can prepend language code if known
        if source_language_code:
            # Some models support language codes, but opus-mt-mul-en handles detection
            input_text = text
        else:
            input_text = text
        
        try:
            # Tokenize
            inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            
            # Translate
            translated = model.generate(**inputs)
            
            # Decode
            translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)
            
            return translated_text.strip()
        except Exception as e:
            logger.error(f"Translation error: {e}")
            raise
    
    def translate_to_hindi(self, text):
        """
        Translate text to Hindi (via English if needed)
        
        Args:
            text: Source text (preferably in English)
            
        Returns:
            Translated text in Hindi
        """
        model, tokenizer = self._get_model("hindi")
        
        try:
            # Tokenize
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            
            # Translate
            translated = model.generate(**inputs)
            
            # Decode
            translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)
            
            return translated_text.strip()
        except Exception as e:
            logger.error(f"Translation error: {e}")
            raise
    
    def translate(self, text, target_language, source_language_code=None):
        """
        Translate text to target language
        
        Args:
            text: Source text
            target_language: "english" or "hindi"
            source_language_code: Optional source language code
            
        Returns:
            Translated text
        """
        target_language = target_language.lower()
        
        if target_language == "english":
            return self.translate_to_english(text, source_language_code)
        elif target_language == "hindi":
            # For Hindi, we first translate to English (if not already)
            # Then translate English to Hindi
            # Note: This is a simplified approach; for production, use a direct model
            english_text = self.translate_to_english(text, source_language_code)
            hindi_text = self.translate_to_hindi(english_text)
            return hindi_text
        else:
            raise ValueError(f"Unsupported target language: {target_language}")


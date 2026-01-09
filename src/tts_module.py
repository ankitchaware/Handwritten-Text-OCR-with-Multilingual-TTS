"""
Text-to-Speech Module for Multilingual Speech Conversion
Supports multiple languages using gTTS (Google Text-to-Speech)
"""

from gtts import gTTS
import os
from io import BytesIO
import base64


class TTSEngine:
    """Handles Text-to-Speech conversion"""
    
    LANGUAGE_CODES = {
        'English': 'en',
        'Hindi': 'hi',
        'Marathi': 'mr',
        'Gujarati': 'gu',
        'Bengali': 'bn',
        'Tamil': 'ta',
        'Telugu': 'te',
        'Kannada': 'kn',
        'Malayalam': 'ml',
        'Punjabi': 'pa',
        'Urdu': 'ur',
        'Sanskrit': 'sa',
        'Spanish': 'es',
        'French': 'fr',
        'German': 'de',
        'Italian': 'it',
        'Portuguese': 'pt',
        'Chinese': 'zh',
        'Japanese': 'ja',
        'Korean': 'ko',
        'Arabic': 'ar',
        'Russian': 'ru'
    }
    
    def __init__(self, output_dir='outputs/audio'):
        """
        Initialize TTS Engine
        
        Args:
            output_dir: Directory to save audio files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def get_supported_languages(self):
        """Get list of supported languages"""
        return list(self.LANGUAGE_CODES.keys())
    
    def text_to_speech(self, text, language='English', slow=False, output_filename=None):
        """
        Convert text to speech
        
        Args:
            text: Text to convert to speech
            language: Language name (e.g., 'English', 'Hindi', 'Marathi')
            slow: Whether to speak slowly
            output_filename: Optional custom filename for output
            
        Returns:
            Path to generated audio file
        """
        if not text or text.strip() == '':
            raise ValueError("Text cannot be empty")
        
        lang_code = self.LANGUAGE_CODES.get(language, 'en')
        
        try:
            tts = gTTS(text=text, lang=lang_code, slow=slow)
            
            if output_filename is None:
                import hashlib
                text_hash = hashlib.md5(text.encode()).hexdigest()[:8]
                output_filename = f"tts_{lang_code}_{text_hash}.mp3"
            
            os.makedirs(self.output_dir, exist_ok=True)
            
            output_path = os.path.join(self.output_dir, output_filename)
            tts.save(output_path)
            
            return output_path
            
        except Exception as e:
            raise Exception(f"Error during TTS conversion: {str(e)}")
    
    def text_to_speech_bytes(self, text, language='English', slow=False):
        """
        Convert text to speech and return as bytes
        
        Args:
            text: Text to convert to speech
            language: Language name
            slow: Whether to speak slowly
            
        Returns:
            Audio bytes
        """
        if not text or text.strip() == '':
            raise ValueError("Text cannot be empty")
        
        lang_code = self.LANGUAGE_CODES.get(language, 'en')
        
        try:
            tts = gTTS(text=text, lang=lang_code, slow=slow)
            audio_buffer = BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            return audio_buffer.read()
            
        except Exception as e:
            raise Exception(f"Error during TTS conversion: {str(e)}")

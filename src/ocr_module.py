import easyocr
import cv2
import numpy as np
from PIL import Image
import os
import re
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    print("PaddleOCR not available. Install with: pip install paddlepaddle paddleocr")

try:
    from PIL.Image import Resampling
    Image.ANTIALIAS = Resampling.LANCZOS
except (ImportError, AttributeError):
    try:
        Image.ANTIALIAS = Image.LANCZOS
    except AttributeError:
        pass


class OCRProcessor:
    """Handles OCR operations for handwritten text"""
    
    def __init__(self, languages=['en', 'hi', 'mr'], ocr_engine='auto'):
        """
        Initialize OCR reader with specified languages
        
        Args:
            languages: List of language codes to support
                      'en' - English
                      'hi' - Hindi
                      'mr' - Marathi (for Modi Lipi)
            ocr_engine: 'easyocr', 'paddleocr', or 'auto' (auto selects based on image)
        """
        self.languages = languages
        self.ocr_engine_type = ocr_engine
        
        paddle_lang_map = {
            'en': 'en',
            'hi': 'hi',
            'mr': 'mr',
            'gu': 'gu',
            'bn': 'bn',
            'ta': 'ta',
            'te': 'te',
            'kn': 'kn',
            'ml': 'ml'
        }
        self.paddle_languages = [paddle_lang_map.get(lang, 'en') for lang in languages if lang in paddle_lang_map]
        
        self.easyocr_reader = None
        self.paddleocr_reader = None
        self.current_engine = None
        
        print("OCR Processor initialized. Engines will be auto-selected based on image content.")
    
    def _init_easyocr(self):
        """Lazy initialization of EasyOCR"""
        if self.easyocr_reader is None:
            print("Initializing EasyOCR...")
            self.easyocr_reader = easyocr.Reader(self.languages, gpu=False)
            print("EasyOCR initialized successfully!")
        return self.easyocr_reader
    
    def _init_paddleocr(self, lang_code='hi'):
        """Lazy initialization of PaddleOCR"""
        if self.paddleocr_reader is None and PADDLEOCR_AVAILABLE:
            print(f"Initializing PaddleOCR with language: {lang_code}...")
            import os
            os.environ['PADDLEOCR_LOG_LEVEL'] = 'ERROR'
            self.paddleocr_reader = PaddleOCR(
                use_angle_cls=True,
                lang=lang_code
            )
            print(f"PaddleOCR initialized successfully with language: {lang_code}!")
        return self.paddleocr_reader
    
    def detect_script_type(self, image_path):
        """
        Detect script type from image to determine best OCR engine
        Uses a quick EasyOCR scan to detect Indic scripts
        
        Args:
            image_path: Path to the image file
            
        Returns:
            'indic' if Indic script detected, 'latin' otherwise
        """
        try:
            if self.easyocr_reader is None:
                self._init_easyocr()
            
            results = self.easyocr_reader.readtext(image_path, detail=0, paragraph=False)
            
            indic_ranges = [
                (0x0900, 0x097F), 
                (0x0980, 0x09FF),  
                (0x0A00, 0x0A7F),  
                (0x0A80, 0x0AFF),  
                (0x0B00, 0x0B7F),  
                (0x0B80, 0x0BFF),  
                (0x0C00, 0x0C7F), 
                (0x0C80, 0x0CFF), 
                (0x0D00, 0x0D7F),  
            ]
            
            text = ' '.join(results)
            for char in text:
                code_point = ord(char)
                for start, end in indic_ranges:
                    if start <= code_point <= end:
                        return 'indic'
            
            return 'latin'
        except Exception as e:
            print(f"Script detection failed: {e}. Defaulting to auto-selection.")
            return 'auto'
    
    def preprocess_image(self, image_path, engine_type='easyocr'):
        """
        Enhanced preprocessing for handwritten text OCR
        
        Args:
            image_path: Path to the image file
            engine_type: 'easyocr' or 'paddleocr' - affects inversion
            
        Returns:
            Preprocessed image array
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        height, width = img.shape[:2]
        
        if height < 300 or width < 300:
            scale = max(300 / height, 300 / width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(filtered)
        
        denoised = cv2.fastNlMeansDenoising(enhanced, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 15, 10
        )

        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
        processed = cv2.erode(cleaned, kernel, iterations=1)     
        if engine_type == 'easyocr':
            processed = cv2.bitwise_not(processed)
        
        return processed
    
    def post_process_text(self, text):
        """
        Post-process OCR text to clean up common errors
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned text
        """
        if not text:
            return text
        text = re.sub(r'\s+', ' ', text)
        replacements = {
            'F': '',  
            '*': '',
            '+': '',
            '-': '',
            '7': '',
            'i': '',
            'f': '',
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        text = re.sub(r' {2,}', ' ', text)
        
        return text.strip()
    
    def _parse_paddleocr_results(self, results):
        """
        Safely parse PaddleOCR results with comprehensive error handling
        
        Args:
            results: PaddleOCR result structure
            
        Returns:
            Tuple of (extracted_text list, all_text list, confidence_scores list)
        """
        extracted_text = []
        all_text = []
        confidence_scores = []
        
        if not results:
            return extracted_text, all_text, confidence_scores
        
        try:
            if results is None:
                return extracted_text, all_text, confidence_scores           
            if isinstance(results, list):
                if len(results) > 0 and isinstance(results[0], list):
                    if len(results[0]) > 0 and isinstance(results[0][0], list):
                        page_results = results[0]
                    else:
                        page_results = results
                else:
                    page_results = results
            else:
                return extracted_text, all_text, confidence_scores
            
            for detection in page_results:
                if not detection:
                    continue
                
                try:
                    if len(detection) >= 2:
                        bbox = detection[0] if isinstance(detection[0], (list, tuple)) else []
                        text_data = detection[1]
                        if isinstance(text_data, tuple):
                            if len(text_data) >= 2:
                                text = str(text_data[0])
                                confidence = float(text_data[1]) if len(text_data) > 1 else 0.9
                            elif len(text_data) == 1:
                                text = str(text_data[0])
                                confidence = 0.9
                            else:
                                continue
                        elif isinstance(text_data, list):
                            if len(text_data) >= 2:
                                text = str(text_data[0])
                                confidence = float(text_data[1]) if len(text_data) > 1 else 0.9
                            elif len(text_data) == 1:
                                text = str(text_data[0])
                                confidence = 0.9
                            else:
                                continue
                        elif isinstance(text_data, str):
                            text = text_data
                            confidence = 0.9
                        else:
                            continue
                        
                        cleaned_text = self.post_process_text(text)
                        if cleaned_text:
                            extracted_text.append({
                                'text': cleaned_text,
                                'confidence': round(confidence * 100, 2),
                                'bbox': bbox
                            })
                            all_text.append(cleaned_text)
                            confidence_scores.append(confidence)
                
                except (IndexError, TypeError, ValueError) as e:
                    continue
        
        except Exception as e:
            print(f"Error parsing PaddleOCR results: {e}")
            print(f"Results type: {type(results)}, Results structure: {str(results)[:200]}")
        
        return extracted_text, all_text, confidence_scores
    
    def extract_text(self, image_path, preprocess=True):
        """
        Extract text from image using OCR with automatic engine selection and fallback
        
        Args:
            image_path: Path to the image file
            preprocess: Whether to preprocess the image
            
        Returns:
            Dictionary containing extracted text and confidence scores
        """
        try:
            if self.ocr_engine_type == 'auto':
                script_type = self.detect_script_type(image_path)
                
                if script_type == 'indic' and PADDLEOCR_AVAILABLE:
                    selected_engine = 'paddleocr'
                    lang_code = 'hi' if 'hi' in self.paddle_languages else (self.paddle_languages[0] if self.paddle_languages else 'en')
                    self._init_paddleocr(lang_code)
                    self.current_engine = 'paddleocr'
                    print(f"Auto-selected PaddleOCR for Indic script detection")
                else:
                    selected_engine = 'easyocr'
                    self._init_easyocr()
                    self.current_engine = 'easyocr'
                    print(f"Auto-selected EasyOCR")
            elif self.ocr_engine_type == 'paddleocr':
                selected_engine = 'paddleocr'
                lang_code = 'hi' if 'hi' in self.paddle_languages else (self.paddle_languages[0] if self.paddle_languages else 'en')
                self._init_paddleocr(lang_code)
                self.current_engine = 'paddleocr'
            else:
                selected_engine = 'easyocr'
                self._init_easyocr()
                self.current_engine = 'easyocr'
            
            extracted_text = []
            all_text = []
            confidence_scores = []
            
            if selected_engine == 'paddleocr' and self.paddleocr_reader:
                try:
                    results = self.paddleocr_reader.ocr(image_path)
                    
                    extracted_text, all_text, confidence_scores = self._parse_paddleocr_results(results)
                    if not all_text and preprocess:
                        processed_img = self.preprocess_image(image_path, engine_type='paddleocr')
                        results = self.paddleocr_reader.ocr(processed_img)
                        extracted_text, all_text, confidence_scores = self._parse_paddleocr_results(results)
                    
                    if not all_text:
                        print("PaddleOCR returned no results, falling back to EasyOCR...")
                        selected_engine = 'easyocr'
                        self._init_easyocr()
                        self.current_engine = 'easyocr'
                        extracted_text = []
                        all_text = []
                        confidence_scores = []
                
                except Exception as paddle_error:
                    print(f"PaddleOCR failed: {paddle_error}. Falling back to EasyOCR...")
                    selected_engine = 'easyocr'
                    self._init_easyocr()
                    self.current_engine = 'easyocr'
                    extracted_text = []
                    all_text = []
                    confidence_scores = []
            
            if selected_engine == 'easyocr' or self.current_engine == 'easyocr':
                try:
                    if preprocess:
                        processed_img = self.preprocess_image(image_path, engine_type='easyocr')
                        results = self.easyocr_reader.readtext(processed_img)
                    else:
                        results = self.easyocr_reader.readtext(image_path)
                    
                    extracted_text = []
                    all_text = []
                    confidence_scores = []
                    
                    for result in results:
                        try:
                            if len(result) >= 3:
                                bbox, text, confidence = result[0], result[1], result[2]
                            elif len(result) >= 2:
                                bbox, text = result[0], result[1]
                                confidence = 0.9
                            else:
                                continue
                            
                            cleaned_text = self.post_process_text(text)
                            
                            if cleaned_text:
                                extracted_text.append({
                                    'text': cleaned_text,
                                    'confidence': round(confidence * 100, 2),
                                    'bbox': bbox
                                })
                                all_text.append(cleaned_text)
                                confidence_scores.append(confidence)
                        except (IndexError, TypeError, ValueError) as e:
                            continue
                
                except Exception as easy_error:
                    raise Exception(f"Both PaddleOCR and EasyOCR failed. EasyOCR error: {easy_error}")
            
            full_text = ' '.join(all_text)
            
            full_text = self.post_process_text(full_text)
            
            avg_confidence = round(np.mean(confidence_scores) * 100, 2) if confidence_scores else 0
            
            return {
                'full_text': full_text,
                'extracted_text': extracted_text,
                'average_confidence': avg_confidence,
                'word_count': len([t for t in all_text if t.strip()]),
                'ocr_engine_used': self.current_engine
            }
            
        except Exception as e:
            raise Exception(f"Error during OCR extraction: {str(e)}")
    
    def extract_text_simple(self, image_path):
        """
        Simple text extraction without preprocessing (faster)
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Extracted text string
        """
        try:
            if self.ocr_engine_type == 'auto':
                script_type = self.detect_script_type(image_path)
                if script_type == 'indic' and PADDLEOCR_AVAILABLE:
                    lang_code = 'hi' if 'hi' in self.paddle_languages else (self.paddle_languages[0] if self.paddle_languages else 'en')
                    self._init_paddleocr(lang_code)
                    engine = 'paddleocr'
                else:
                    self._init_easyocr()
                    engine = 'easyocr'
            elif self.ocr_engine_type == 'paddleocr':
                lang_code = 'hi' if 'hi' in self.paddle_languages else (self.paddle_languages[0] if self.paddle_languages else 'en')
                self._init_paddleocr(lang_code)
                engine = 'paddleocr'
            else:
                self._init_easyocr()
                engine = 'easyocr'
            
            if engine == 'paddleocr' and self.paddleocr_reader:
                results = self.paddleocr_reader.ocr(image_path)
                text_list = []
                if results:
                    page_results = results[0] if isinstance(results, list) and len(results) > 0 and isinstance(results[0], list) else results
                    for line in page_results:
                        if line and len(line) >= 2:
                            try:
                                text_info = line[1]
                                if isinstance(text_info, tuple) and len(text_info) >= 1:
                                    text = text_info[0]
                                elif isinstance(text_info, list) and len(text_info) >= 1:
                                    text = text_info[0]
                                elif isinstance(text_info, str):
                                    text = text_info
                                else:
                                    continue
                                cleaned = self.post_process_text(text)
                                if cleaned:
                                    text_list.append(cleaned)
                            except (IndexError, TypeError):
                                continue
            else:
                results = self.easyocr_reader.readtext(image_path)
                text_list = [self.post_process_text(result[1]) for result in results]
            return ' '.join(text_list)
        except Exception as e:
            raise Exception(f"Error during simple OCR extraction: {str(e)}")

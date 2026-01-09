# Handwritten Text OCR with Multilingual TTS

A comprehensive Optical Character Recognition (OCR) system that extracts handwritten text from images and converts it to speech in multiple languages. This system supports script-based languages including Modi Lipi and Samarkan scripts.

## Features

-  **Handwritten Text Recognition**: Extract text from handwritten images using EasyOCR
-  **Multilingual Support**: Supports multiple languages including:
  - English, Hindi, Marathi (for Modi Lipi)
  - Gujarati, Bengali, Tamil, Telugu, Kannada, Malayalam
  - And many more...
- **Text-to-Speech**: Convert extracted text to speech in any selected language
-  **User-Friendly Interface**: Clean and intuitive Streamlit-based web interface
- **Image Preprocessing**: Optional image preprocessing for better OCR accuracy
- **OCR Statistics**: View confidence scores and detection statistics

## Project Structure

```
OCR_project/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── sample_images/        # Sample images for testing
│   ├── images.jpg
│   ├── modi lipi.jpeg
│   ├── samarkan-1.jpg
│   └── ...
├── src/                  # Source code modules
│   ├── ocr_module.py    # OCR processing module
│   ├── tts_module.py    # Text-to-speech module
│   └── utils.py         # Utility functions
├── outputs/             # Generated outputs
│   └── audio/          # Generated audio files
└── temp/               # Temporary files
```

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd OCR_project
   ```

2. **Create and activate virtual environment (if not already done):**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser:**
   - The app will automatically open in your default browser
   - Or navigate to `http://localhost:8501`

3. **Using the Application:**
   - **Initialize OCR Engine**: Click "Initialize OCR Engine" in the sidebar (first time may take a minute)
   - **Upload Image**: Upload an image containing handwritten text, or select from sample images
   - **Extract Text**: Click "Extract Text" to perform OCR
   - **Generate Speech**: Select TTS language and click "Generate Speech" to convert text to audio
   - **Download Audio**: Download the generated audio file

## Configuration

### OCR Languages
Select one or more languages in the sidebar for OCR processing:
- `en` - English
- `hi` - Hindi
- `mr` - Marathi (recommended for Modi Lipi)
- `gu` - Gujarati
- And more...

### TTS Languages
Choose from 20+ languages for text-to-speech conversion in the sidebar.

### Image Preprocessing
Enable/disable image preprocessing for potentially better OCR accuracy (may be slower).

## Technical Details

### OCR Engine
- Uses **EasyOCR** library which supports 80+ languages
- Includes image preprocessing (denoising, thresholding, dilation)
- Provides confidence scores for each detected text region

### TTS Engine
- Uses **gTTS** (Google Text-to-Speech) for high-quality speech synthesis
- Supports 20+ languages
- Generates MP3 audio files

### Accuracy
- Expected accuracy: 70-80% for handwritten text
- Accuracy depends on:
  - Image quality
  - Handwriting clarity
  - Script complexity
  - Language selection

## Sample Images

The `sample_images/` folder contains test images including:
- Modi Lipi script samples
- Samarkan script samples
- General handwritten text samples

## Troubleshooting

1. **OCR initialization is slow:**
   - First-time initialization downloads model files (one-time)
   - Subsequent runs are faster

2. **Low OCR accuracy:**
   - Try enabling image preprocessing
   - Ensure good image quality
   - Select appropriate OCR languages

3. **TTS errors:**
   - Check internet connection (gTTS requires internet)
   - Verify text is not empty
   - Try a different language

## Dependencies

- `streamlit`: Web interface framework
- `easyocr`: OCR engine
- `opencv-python`: Image processing
- `pillow`: Image handling
- `gtts`: Text-to-speech
- `numpy`: Numerical operations
- `torch`: Deep learning framework (required by EasyOCR)

## License

This project is for educational purposes.

## Author

Developed for Assignment 1: Handwritten Text OCR with Multilingual Speech Conversion

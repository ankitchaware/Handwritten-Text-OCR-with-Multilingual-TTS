"""
Streamlit Frontend for Handwritten Text OCR with Multilingual TTS
"""

import streamlit as st
import os
from PIL import Image
import base64
from src.ocr_module import OCRProcessor
from src.tts_module import TTSEngine
from src.utils import ensure_dir, validate_image_file, get_file_size_mb

try:
    from PIL.Image import Resampling
    Image.ANTIALIAS = Resampling.LANCZOS
except (ImportError, AttributeError):
    try:
        Image.ANTIALIAS = Image.LANCZOS
    except AttributeError:
        pass

st.set_page_config(
    page_title="Handwritten Text OCR with TTS",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        margin-bottom: 1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

if 'ocr_processor' not in st.session_state:
    st.session_state.ocr_processor = None
if 'tts_engine' not in st.session_state:
    st.session_state.tts_engine = None
if 'extracted_text' not in st.session_state:
    st.session_state.extracted_text = ""
if 'ocr_results' not in st.session_state:
    st.session_state.ocr_results = None

st.markdown('<h1 class="main-header"> Handwritten Text OCR with Multilingual TTS</h1>', unsafe_allow_html=True)
st.markdown("---")

with st.sidebar:

    st.subheader("OCR Languages")
    ocr_languages = st.multiselect(
        "Select OCR Languages",
        options=['en', 'hi', 'mr', 'gu', 'bn', 'ta', 'te', 'kn', 'ml'],
        default=['en', 'hi', 'mr'],
        help="Select languages for OCR. 'mr' (Marathi) helps with Modi Lipi script."
    )
    
    use_preprocessing = st.checkbox(
        "Use Image Preprocessing",
        value=True,
        help="Enable enhanced image preprocessing for better OCR accuracy (recommended for handwritten text)"
    )
    
    st.markdown("---")
    
    st.subheader("TTS Language")
    tts_engine = TTSEngine()
    tts_languages = tts_engine.get_supported_languages()
    selected_tts_lang = st.selectbox(
        "Select TTS Language",
        options=tts_languages,
        index=0,
        help="Select language for text-to-speech conversion"
    )
    
    tts_slow = st.checkbox(
        "Slow Speech",
        value=False,
        help="Enable slower speech rate"
    )
    
    st.markdown("---")
    
    if st.button("Initialize OCR Engine", use_container_width=True):
        with st.spinner("Initializing OCR Engine... This may take a minute on first run."):
            try:
                st.session_state.ocr_processor = OCRProcessor(
                    languages=ocr_languages,
                    ocr_engine='auto'  
                )
                st.session_state.tts_engine = TTSEngine()
                st.success("OCR Engine initialized! Will auto-select best engine based on image content.")
            except Exception as e:
                st.error(f"Error initializing OCR: {str(e)}")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Upload an image containing handwritten text"
    )
    
    st.markdown("**OR Select from Sample Images**")
    sample_images_dir = "sample_images"
    selected_sample = "None"  
    if os.path.exists(sample_images_dir):
        sample_images = [f for f in os.listdir(sample_images_dir) 
                        if validate_image_file(f)]
        if sample_images:
            selected_sample = st.selectbox(
                "Choose a sample image",
                options=["None"] + sample_images,
                index=0
            )
            
            if selected_sample != "None":
                sample_path = os.path.join(sample_images_dir, selected_sample)
                st.image(sample_path, caption=selected_sample, width='stretch')
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width='stretch')
        
        temp_dir = "temp"
        ensure_dir(temp_dir)
        temp_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("Extract Text", use_container_width=True, type="primary"):
            if st.session_state.ocr_processor is None:
                st.warning("Please initialize OCR Engine first from the sidebar!")
            else:
                with st.spinner("Extracting text from image..."):
                    try:
                        results = st.session_state.ocr_processor.extract_text(
                            temp_path, 
                            preprocess=use_preprocessing
                        )
                        st.session_state.extracted_text = results['full_text']
                        st.session_state.ocr_results = results
                        st.success("Text extracted successfully!")
                    except Exception as e:
                        st.error(f"Error extracting text: {str(e)}")
    
    if selected_sample != "None" and st.session_state.ocr_processor is not None:
        if st.button("Extract from Sample", use_container_width=True, type="primary"):
            sample_path = os.path.join(sample_images_dir, selected_sample)
            with st.spinner("Extracting text from sample image..."):
                try:
                    results = st.session_state.ocr_processor.extract_text(
                        sample_path,
                        preprocess=use_preprocessing
                    )
                    st.session_state.extracted_text = results['full_text']
                    st.session_state.ocr_results = results
                    st.success("Text extracted successfully!")
                except Exception as e:
                    st.error(f"Error extracting text: {str(e)}")

with col2:
    st.subheader("Extracted Text")
    
    if st.session_state.extracted_text:
        st.text_area(
            "Extracted Text",
            value=st.session_state.extracted_text,
            height=200,
            disabled=False,
            key="extracted_text_display"
        )
        
        edited_text = st.text_area(
            "Edit Text (if needed)",
            value=st.session_state.extracted_text,
            height=150,
            key="edited_text"
        )
        
        if edited_text != st.session_state.extracted_text:
            st.session_state.extracted_text = edited_text
        
        if st.session_state.ocr_results:
            with st.expander("OCR Statistics"):
                st.metric("Average Confidence", f"{st.session_state.ocr_results['average_confidence']}%")
                st.metric("Word Count", st.session_state.ocr_results['word_count'])
                st.metric("Detected Regions", len(st.session_state.ocr_results['extracted_text']))
                if 'ocr_engine_used' in st.session_state.ocr_results:
                    engine_used = st.session_state.ocr_results['ocr_engine_used'].upper()
                    st.info(f"OCR Engine Used: **{engine_used}** (auto-selected based on image content)")
        
        st.markdown("---")
        st.subheader("Text-to-Speech")
        
        if st.button("Generate Speech", use_container_width=True, type="primary"):
            if not st.session_state.extracted_text or st.session_state.extracted_text.strip() == "":
                st.warning("No text available for TTS conversion!")
            else:
                with st.spinner(f"Generating speech in {selected_tts_lang}..."):
                    try:
                        if st.session_state.tts_engine is None:
                            st.session_state.tts_engine = TTSEngine()
                        
                        audio_path = st.session_state.tts_engine.text_to_speech(
                            text=st.session_state.extracted_text,
                            language=selected_tts_lang,
                            slow=tts_slow
                        )
                        
                        st.success("Audio generated successfully!")
                        
                        audio_file = open(audio_path, 'rb')
                        audio_bytes = audio_file.read()
                        st.audio(audio_bytes, format='audio/mp3')
                        
                        st.download_button(
                            label="Download Audio",
                            data=audio_bytes,
                            file_name=os.path.basename(audio_path),
                            mime="audio/mp3"
                        )
                        
                    except Exception as e:
                        st.error(f"Error generating speech: {str(e)}")
    else:
        st.info("Upload an image and extract text to see results here")

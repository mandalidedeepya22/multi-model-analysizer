"""
OCR Engine module for extracting text from images and scanned documents.
Supports multiple OCR engines including Tesseract and EasyOCR.
"""

from typing import Dict, List, Any, Optional, Union, Tuple
from pathlib import Path
import logging
import numpy as np
from PIL import Image
import io

logger = logging.getLogger(__name__)


class OCREngine:
    """
    A class to perform Optical Character Recognition on images and PDFs.
    
    Supports:
    - Tesseract OCR (for printed text)
    - EasyOCR (for handwritten text and multiple languages)
    - Image preprocessing for better accuracy
    - Multi-page document handling
    """
    
    def __init__(self, 
                 tesseract_cmd: str = None,
                 languages: List[str] = ['eng'],
                 use_gpu: bool = False):
        """
        Initialize OCR Engine.
        
        Args:
            tesseract_cmd: Path to Tesseract executable (if not in PATH)
            languages: List of language codes for OCR
            use_gpu: Whether to use GPU acceleration (for EasyOCR)
        """
        self.languages = languages
        self.use_gpu = use_gpu
        self.tesseract_cmd = tesseract_cmd
        
        # Initialize Tesseract if available
        self.tesseract_available = self._check_tesseract()
        
        # Initialize EasyOCR if available
        self.easyocr_available = self._check_easyocr()
        self._easyocr_reader = None
        
        logger.info(f"OCREngine initialized. Tesseract: {self.tesseract_available}, EasyOCR: {self.easyocr_available}")
    
    def _check_tesseract(self) -> bool:
        """Check if Tesseract is available."""
        try:
            import pytesseract
            
            if self.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            
            # Test Tesseract
            pytesseract.get_tesseract_version()
            return True
            
        except (ImportError, Exception) as e:
            logger.warning(f"Tesseract not available: {e}")
            return False
    
    def _check_easyocr(self) -> bool:
        """Check if EasyOCR is available."""
        try:
            import easyocr
            return True
        except ImportError as e:
            logger.warning(f"EasyOCR not available: {e}")
            return False
    
    def _get_easyocr_reader(self):
        """Get or create EasyOCR reader instance."""
        if self._easyocr_reader is None and self.easyocr_available:
            try:
                import easyocr
                self._easyocr_reader = easyocr.Reader(
                    self.languages,
                    gpu=self.use_gpu,
                    verbose=False
                )
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
        
        return self._easyocr_reader
    
    def extract_text(self, 
                    image_input: Union[str, Path, bytes, Image.Image],
                    engine: str = 'auto',
                    preprocess: bool = True) -> str:
        """
        Extract text from an image.
        
        Args:
            image_input: Image file path, bytes, or PIL Image
            engine: OCR engine to use ('tesseract', 'easyocr', 'auto')
            preprocess: Whether to preprocess image for better results
        
        Returns:
            Extracted text as string
        """
        # Load image
        image = self._load_image(image_input)
        if image is None:
            return ""
        
        # Preprocess if needed
        if preprocess:
            image = self._preprocess_image(image)
        
        # Choose engine
        if engine == 'auto':
            engine = 'tesseract' if self.tesseract_available else 'easyocr'
        
        # Extract text
        if engine == 'tesseract' and self.tesseract_available:
            return self._extract_with_tesseract(image)
        elif engine == 'easyocr' and self.easyocr_available:
            return self._extract_with_easyocr(image)
        else:
            logger.error("No OCR engine available")
            return ""
    
    def extract_text_detailed(self, 
                             image_input: Union[str, Path, bytes, Image.Image],
                             engine: str = 'auto',
                             preprocess: bool = True) -> Dict[str, Any]:
        """
        Extract text with detailed information (bounding boxes, confidence).
        
        Args:
            image_input: Image file path, bytes, or PIL Image
            engine: OCR engine to use
            preprocess: Whether to preprocess image
        
        Returns:
            Dictionary containing text and metadata
        """
        # Load image
        image = self._load_image(image_input)
        if image is None:
            return {'text': '', 'blocks': [], 'confidence': 0}
        
        # Preprocess if needed
        if preprocess:
            image = self._preprocess_image(image)
        
        # Choose engine
        if engine == 'auto':
            engine = 'tesseract' if self.tesseract_available else 'easyocr'
        
        # Extract text with details
        if engine == 'tesseract' and self.tesseract_available:
            return self._extract_with_tesseract_detailed(image)
        elif engine == 'easyocr' and self.easyocr_available:
            return self._extract_with_easyocr_detailed(image)
        else:
            logger.error("No OCR engine available")
            return {'text': '', 'blocks': [], 'confidence': 0}
    
    def extract_from_pdf(self, 
                        pdf_path: Union[str, Path],
                        pages: Optional[List[int]] = None,
                        engine: str = 'auto') -> Dict[int, str]:
        """
        Extract text from a PDF file (especially scanned PDFs).
        
        Args:
            pdf_path: Path to PDF file
            pages: List of page numbers to process (None for all)
            engine: OCR engine to use
        
        Returns:
            Dictionary mapping page numbers to extracted text
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("PyMuPDF not available for PDF to image conversion")
            return {}
        
        results = {}
        
        try:
            doc = fitz.open(pdf_path)
            
            # Determine which pages to process
            if pages is None:
                pages_to_process = range(len(doc))
            else:
                pages_to_process = [p for p in pages if 0 <= p < len(doc)]
            
            for page_num in pages_to_process:
                page = doc[page_num]
                
                # Convert page to image
                mat = fitz.Matrix(2, 2)  # 2x zoom for better quality
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                image = Image.open(io.BytesIO(img_data))
                
                # Extract text
                text = self.extract_text(image, engine=engine)
                results[page_num + 1] = text  # 1-indexed page numbers
            
            doc.close()
            
        except Exception as e:
            logger.error(f"Failed to extract text from PDF: {e}")
        
        return results
    
    def extract_handwritten_text(self, 
                                image_input: Union[str, Path, bytes, Image.Image]) -> str:
        """
        Extract handwritten text (uses EasyOCR which handles handwriting better).
        
        Args:
            image_input: Image file path, bytes, or PIL Image
        
        Returns:
            Extracted handwritten text
        """
        # Use EasyOCR for handwriting
        return self.extract_text(image_input, engine='easyocr', preprocess=True)
    
    def _load_image(self, image_input: Union[str, Path, bytes, Image.Image]) -> Optional[Image.Image]:
        """Load image from various sources."""
        try:
            if isinstance(image_input, (str, Path)):
                return Image.open(image_input)
            elif isinstance(image_input, bytes):
                return Image.open(io.BytesIO(image_input))
            elif isinstance(image_input, Image.Image):
                return image_input
            else:
                logger.error(f"Unsupported image input type: {type(image_input)}")
                return None
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            return None
    
    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR results.
        
        Args:
            image: PIL Image
        
        Returns:
            Preprocessed PIL Image
        """
        from PIL import ImageFilter, ImageEnhance
        
        # Convert to grayscale
        if image.mode != 'L':
            img = image.convert('L')
        else:
            img = image.copy()
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.5)
        
        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(2.0)
        
        # Apply median filter to reduce noise
        img = img.filter(ImageFilter.MedianFilter(size=3))
        
        # Binarize
        img = img.point(lambda x: 0 if x < 140 else 255, '1')
        
        # Upscale if too small
        width, height = img.size
        if width < 300 or height < 300:
            scale_factor = max(300 / width, 300 / height)
            new_size = (int(width * scale_factor), int(height * scale_factor))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        return img
    
    def _extract_with_tesseract(self, image: Image.Image) -> str:
        """Extract text using Tesseract."""
        try:
            import pytesseract
            
            lang = '+'.join(self.languages)
            text = pytesseract.image_to_string(image, lang=lang)
            return text.strip()
            
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return ""
    
    def _extract_with_tesseract_detailed(self, image: Image.Image) -> Dict[str, Any]:
        """Extract text with Tesseract including metadata."""
        try:
            import pytesseract
            
            lang = '+'.join(self.languages)
            
            # Get detailed data
            data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)
            
            # Process blocks
            blocks = []
            n_boxes = len(data['level'])
            
            for i in range(n_boxes):
                if int(data['conf'][i]) > -1:  # -1 means no confidence
                    block = {
                        'text': data['text'][i],
                        'confidence': int(data['conf'][i]),
                        'x': data['left'][i],
                        'y': data['top'][i],
                        'width': data['width'][i],
                        'height': data['height'][i],
                        'level': int(data['level'][i])
                    }
                    blocks.append(block)
            
            # Calculate overall confidence
            confidences = [b['confidence'] for b in blocks if b['confidence'] > 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            # Get full text
            text = pytesseract.image_to_string(image, lang=lang)
            
            return {
                'text': text.strip(),
                'blocks': blocks,
                'confidence': avg_confidence
            }
            
        except Exception as e:
            logger.error(f"Tesseract detailed extraction failed: {e}")
            return {'text': '', 'blocks': [], 'confidence': 0}
    
    def _extract_with_easyocr(self, image: Image.Image) -> str:
        """Extract text using EasyOCR."""
        try:
            reader = self._get_easyocr_reader()
            if reader is None:
                return ""
            
            # Convert PIL Image to numpy array
            img_array = np.array(image)
            
            # Extract text
            results = reader.readtext(img_array)
            
            # Combine text
            texts = [result[1] for result in results]
            return '\n'.join(texts).strip()
            
        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            return ""
    
    def _extract_with_easyocr_detailed(self, image: Image.Image) -> Dict[str, Any]:
        """Extract text with EasyOCR including metadata."""
        try:
            reader = self._get_easyocr_reader()
            if reader is None:
                return {'text': '', 'blocks': [], 'confidence': 0}
            
            # Convert PIL Image to numpy array
            img_array = np.array(image)
            
            # Extract text
            results = reader.readtext(img_array)
            
            # Process results
            blocks = []
            texts = []
            confidences = []
            
            for result in results:
                bbox, text, confidence = result
                texts.append(text)
                confidences.append(confidence)
                
                # Convert bbox to rect
                if len(bbox) == 4:
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    x, y = min(x_coords), min(y_coords)
                    w = max(x_coords) - min(x_coords)
                    h = max(y_coords) - min(y_coords)
                else:
                    x, y, w, h = 0, 0, 0, 0
                
                blocks.append({
                    'text': text,
                    'confidence': confidence,
                    'x': x,
                    'y': y,
                    'width': w,
                    'height': h
                })
            
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            return {
                'text': '\n'.join(texts).strip(),
                'blocks': blocks,
                'confidence': avg_confidence
            }
            
        except Exception as e:
            logger.error(f"EasyOCR detailed extraction failed: {e}")
            return {'text': '', 'blocks': [], 'confidence': 0}
    
    def batch_extract(self, 
                     image_paths: List[Union[str, Path]],
                     engine: str = 'auto',
                     preprocess: bool = True) -> Dict[str, str]:
        """
        Batch extract text from multiple images.
        
        Args:
            image_paths: List of image file paths
            engine: OCR engine to use
            preprocess: Whether to preprocess images
        
        Returns:
            Dictionary mapping file paths to extracted text
        """
        results = {}
        
        for i, path in enumerate(image_paths):
            logger.info(f"Processing {i+1}/{len(image_paths)}: {path}")
            text = self.extract_text(path, engine=engine, preprocess=preprocess)
            results[str(path)] = text
        
        return results
    
    def get_supported_languages(self) -> List[str]:
        """
        Get list of supported languages.
        
        Returns:
            List of supported language codes
        """
        if self.tesseract_available:
            try:
                import pytesseract
                return pytesseract.get_languages(config='')
            except:
                pass
        
        # Default languages
        return ['eng', 'fra', 'deu', 'spa', 'ita', 'por', 'rus', 'jpn', 'kor', 'chi_sim', 'chi_tra']
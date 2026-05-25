"""
PDF Reader module for extracting text and metadata from PDF files.
Handles both text-based and scanned PDFs.
"""

import pdfplumber
import PyPDF2
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import logging
from PIL import Image
import io

logger = logging.getLogger(__name__)


class PDFReader:
    """
    A class to read and extract content from PDF files.
    
    Supports:
    - Text extraction from native PDFs
    - Page-by-page extraction
    - Metadata extraction
    - Detection of scanned vs text-based PDFs
    """
    
    def __init__(self, file_path: str):
        """
        Initialize PDFReader with a PDF file path.
        
        Args:
            file_path: Path to the PDF file
        """
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        self._validate_pdf()
        self.pages_count = self._get_page_count()
        logger.info(f"PDFReader initialized for {file_path} with {self.pages_count} pages")
    
    def _validate_pdf(self):
        """Validate that the file is a valid PDF."""
        try:
            with open(self.file_path, 'rb') as f:
                header = f.read(5)
                if header != b'%PDF-':
                    raise ValueError("Invalid PDF file format")
        except Exception as e:
            logger.error(f"PDF validation failed: {e}")
            raise
    
    def _get_page_count(self) -> int:
        """Get the total number of pages in the PDF."""
        try:
            with pdfplumber.open(self.file_path) as pdf:
                return len(pdf.pages)
        except Exception as e:
            logger.error(f"Failed to get page count: {e}")
            return 0
    
    def extract_text(self, pages: Optional[List[int]] = None) -> str:
        """
        Extract text from the PDF.
        
        Args:
            pages: Optional list of page numbers (0-indexed) to extract.
                  If None, extracts from all pages.
        
        Returns:
            Extracted text as a single string.
        """
        try:
            text_pages = []
            
            with pdfplumber.open(self.file_path) as pdf:
                pages_to_process = pages if pages is not None else range(len(pdf.pages))
                
                for page_num in pages_to_process:
                    if 0 <= page_num < len(pdf.pages):
                        page = pdf.pages[page_num]
                        text = page.extract_text() or ""
                        if text.strip():
                            text_pages.append(f"--- Page {page_num + 1} ---\n{text}")
            
            return "\n\n".join(text_pages)
            
        except Exception as e:
            logger.error(f"Text extraction failed: {e}")
            return ""
    
    def extract_text_by_page(self) -> Dict[int, str]:
        """
        Extract text from each page separately.
        
        Returns:
            Dictionary mapping page numbers (1-indexed) to text content.
        """
        try:
            page_texts = {}
            
            with pdfplumber.open(self.file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    page_texts[i + 1] = text
            
            return page_texts
            
        except Exception as e:
            logger.error(f"Page-by-page text extraction failed: {e}")
            return {}
    
    def extract_metadata(self) -> Dict[str, Any]:
        """
        Extract metadata from the PDF.
        
        Returns:
            Dictionary containing PDF metadata.
        """
        try:
            metadata = {
                'file_name': self.file_path.name,
                'file_size': self.file_path.stat().st_size,
                'pages': self.pages_count
            }
            
            with open(self.file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                if reader.metadata:
                    pdf_meta = reader.metadata
                    metadata.update({
                        'title': pdf_meta.get('/Title', 'N/A'),
                        'author': pdf_meta.get('/Author', 'N/A'),
                        'subject': pdf_meta.get('/Subject', 'N/A'),
                        'creator': pdf_meta.get('/Creator', 'N/A'),
                        'producer': pdf_meta.get('/Producer', 'N/A'),
                        'creation_date': str(pdf_meta.get('/CreationDate', 'N/A')),
                        'modification_date': str(pdf_meta.get('/ModDate', 'N/A'))
                    })
            
            return metadata
            
        except Exception as e:
            logger.error(f"Metadata extraction failed: {e}")
            return {'error': str(e)}
    
    def is_scanned(self) -> bool:
        """
        Detect if the PDF is scanned (image-based) or text-based.
        
        Returns:
            True if PDF appears to be scanned, False otherwise.
        """
        try:
            with pdfplumber.open(self.file_path) as pdf:
                # Check first few pages
                sample_pages = min(3, len(pdf.pages))
                text_samples = []
                
                for i in range(sample_pages):
                    text = pdf.pages[i].extract_text() or ""
                    text_samples.append(len(text.strip()))
                
                # If very little text is found, likely scanned
                avg_text_length = sum(text_samples) / len(text_samples)
                return avg_text_length < 100
                
        except Exception as e:
            logger.error(f"Scanned detection failed: {e}")
            return True  # Assume scanned if detection fails
    
    def extract_page_as_image(self, page_num: int, dpi: int = 150) -> Optional[Image.Image]:
        """
        Convert a PDF page to an image.
        
        Args:
            page_num: Page number (0-indexed)
            dpi: Resolution in dots per inch
        
        Returns:
            PIL Image object or None if conversion fails
        """
        try:
            import fitz  # PyMuPDF
            
            doc = fitz.open(self.file_path)
            page = doc[page_num]
            
            # Render page to image
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            
            # Convert to PIL Image
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            doc.close()
            return img
            
        except ImportError:
            logger.warning("PyMuPDF not available for image conversion")
            return None
        except Exception as e:
            logger.error(f"Page to image conversion failed: {e}")
            return None
    
    def get_document_structure(self) -> Dict[str, Any]:
        """
        Extract document structure including headings and sections.
        
        Returns:
            Dictionary containing document structure information.
        """
        try:
            structure = {
                'headings': [],
                'sections': [],
                'page_count': self.pages_count
            }
            
            with pdfplumber.open(self.file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    lines = text.split('\n')
                    
                    for line in lines:
                        line = line.strip()
                        if line:
                            # Simple heading detection
                            if (line.isupper() and len(line) > 5) or \
                               (line.endswith(':') and len(line) < 100):
                                structure['headings'].append({
                                    'text': line,
                                    'page': i + 1
                                })
            
            return structure
            
        except Exception as e:
            logger.error(f"Document structure extraction failed: {e}")
            return {'error': str(e)}
    
    def extract_with_formatting(self) -> List[Dict[str, Any]]:
        """
        Extract text with basic formatting information.
        
        Returns:
            List of dictionaries containing text and formatting info.
        """
        try:
            formatted_text = []
            
            with pdfplumber.open(self.file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    chars = page.chars
                    if not chars:
                        continue
                    
                    # Group characters by line
                    lines = {}
                    for char in chars:
                        y0 = round(char['top'])
                        if y0 not in lines:
                            lines[y0] = []
                        lines[y0].append(char)
                    
                    page_text = []
                    for y0 in sorted(lines.keys()):
                        line_chars = sorted(lines[y0], key=lambda c: c['x0'])
                        line_text = ''.join(c['text'] for c in line_chars)
                        
                        # Detect formatting
                        is_bold = any(c.get('fontname', '').lower().find('bold') != -1 for c in line_chars)
                        is_italic = any(c.get('fontname', '').lower().find('italic') != -1 for c in line_chars)
                        font_size = line_chars[0].get('size', 12) if line_chars else 12
                        
                        page_text.append({
                            'text': line_text,
                            'page': i + 1,
                            'bold': is_bold,
                            'italic': is_italic,
                            'font_size': font_size
                        })
                    
                    formatted_text.extend(page_text)
            
            return formatted_text
            
        except Exception as e:
            logger.error(f"Formatted text extraction failed: {e}")
            return []
    
    def close(self):
        """Clean up resources."""
        pass  # pdfplumber handles cleanup with context manager
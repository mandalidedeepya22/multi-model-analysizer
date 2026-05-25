"""
Image Reader module for processing and analyzing images.
Handles various image formats and provides preprocessing capabilities.
"""

from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
import logging
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import io

logger = logging.getLogger(__name__)


class ImageReader:
    """
    A class to read, process, and analyze images.
    
    Supports:
    - Multiple image formats (JPG, PNG, TIFF, BMP, GIF)
    - Image preprocessing for OCR
    - Basic image analysis
    - Image resizing and optimization
    """
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.gif', '.webp'}
    
    def __init__(self, file_path: Union[str, Path, bytes]):
        """
        Initialize ImageReader with an image file path or bytes.
        
        Args:
            file_path: Path to image file or bytes content
        """
        if isinstance(file_path, bytes):
            self.image = Image.open(io.BytesIO(file_path))
            self.file_path = Path("uploaded_image")
        else:
            self.file_path = Path(file_path)
            if not self.file_path.exists():
                raise FileNotFoundError(f"Image file not found: {file_path}")
            self.image = Image.open(self.file_path)
        
        self.original_image = self.image.copy()
        self.format = self.image.format
        self.mode = self.image.mode
        self.size = self.image.size
        
        logger.info(f"ImageReader initialized: {self.file_path.name}, size: {self.size}, format: {self.format}")
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Extract image metadata.
        
        Returns:
            Dictionary containing image metadata.
        """
        metadata = {
            'filename': self.file_path.name,
            'format': self.format,
            'mode': self.mode,
            'width': self.size[0],
            'height': self.size[1],
            'file_size': self.file_path.stat().st_size if self.file_path.exists() else 0
        }
        
        # Get EXIF data if available
        try:
            exif_data = self.image._getexif()
            if exif_data:
                metadata['exif'] = dict(exif_data)
        except:
            pass
        
        return metadata
    
    def preprocess_for_ocr(self, 
                          enhance_contrast: bool = True,
                          denoise: bool = True,
                          binarize: bool = True,
                          deskew: bool = True) -> Image.Image:
        """
        Preprocess image for optimal OCR results.
        
        Args:
            enhance_contrast: Whether to enhance contrast
            denoise: Whether to apply denoising
            binarize: Whether to convert to binary (black and white)
            deskew: Whether to correct skew
        
        Returns:
            Preprocessed PIL Image
        """
        # Convert to grayscale
        if self.image.mode != 'L':
            img = self.image.convert('L')
        else:
            img = self.image.copy()
        
        # Enhance contrast
        if enhance_contrast:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(2.0)
            
            # Also enhance sharpness
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(2.0)
        
        # Denoise
        if denoise:
            img = img.filter(ImageFilter.MedianFilter(size=3))
        
        # Binarize
        if binarize:
            img = img.point(lambda x: 0 if x < 128 else 255, '1')
        
        # Deskew
        if deskew:
            img = self._deskew_image(img)
        
        # Upscale if too small
        width, height = img.size
        if width < 300 or height < 300:
            scale_factor = max(300 / width, 300 / height)
            new_size = (int(width * scale_factor), int(height * scale_factor))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        return img
    
    def _deskew_image(self, img: Image.Image) -> Image.Image:
        """
        Correct skew in the image.
        
        Args:
            img: PIL Image to deskew
        
        Returns:
            Deskewed PIL Image
        """
        try:
            import cv2
            
            # Convert to OpenCV format
            img_array = np.array(img)
            
            # Get coordinates of all non-zero points
            coords = np.column_stack(np.where(img_array > 0))
            
            if len(coords) == 0:
                return img
            
            # Fit a minimum area rectangle
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            
            # Adjust angle
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            
            # Rotate image
            if abs(angle) > 0.5:  # Only rotate if significant skew
                (h, w) = img_array.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(
                    img_array, 
                    M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
                img = Image.fromarray(rotated)
            
            return img
            
        except ImportError:
            logger.warning("OpenCV not available for deskewing")
            return img
        except Exception as e:
            logger.error(f"Deskewing failed: {e}")
            return img
    
    def resize(self, max_width: int = 1920, max_height: int = 1080) -> Image.Image:
        """
        Resize image while maintaining aspect ratio.
        
        Args:
            max_width: Maximum width
            max_height: Maximum height
        
        Returns:
            Resized PIL Image
        """
        width, height = self.image.size
        
        if width <= max_width and height <= max_height:
            return self.image.copy()
        
        ratio = min(max_width / width, max_height / height)
        new_size = (int(width * ratio), int(height * ratio))
        
        return self.image.resize(new_size, Image.Resampling.LANCZOS)
    
    def compress(self, quality: int = 85) -> bytes:
        """
        Compress image to reduce file size.
        
        Args:
            quality: JPEG quality (1-100)
        
        Returns:
            Compressed image as bytes
        """
        buffer = io.BytesIO()
        
        # Convert to RGB if necessary
        img = self.image
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')
        
        img.save(buffer, format='JPEG', quality=quality, optimize=True)
        return buffer.getvalue()
    
    def extract_text_regions(self) -> List[Dict[str, Any]]:
        """
        Identify potential text regions in the image.
        
        Returns:
            List of dictionaries containing text region information.
        """
        try:
            import cv2
            
            # Convert to OpenCV format
            img_array = np.array(self.image.convert('L'))
            
            # Threshold to get text regions
            _, thresh = cv2.threshold(img_array, 150, 255, cv2.THRESH_BINARY_INV)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            text_regions = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filter for potential text regions
                if (w > 10 and h > 10 and 
                    w < img_array.shape[1] * 0.9 and 
                    h < img_array.shape[0] * 0.1):
                    
                    text_regions.append({
                        'x': x,
                        'y': y,
                        'width': w,
                        'height': h,
                        'area': w * h
                    })
            
            # Sort regions top-to-bottom, left-to-right
            text_regions.sort(key=lambda r: (r['y'] // 10 * 10, r['x']))
            
            return text_regions
            
        except ImportError:
            logger.warning("OpenCV not available for text region detection")
            return []
        except Exception as e:
            logger.error(f"Text region extraction failed: {e}")
            return []
    
    def detect_edges(self) -> Image.Image:
        """
        Detect edges in the image.
        
        Returns:
            PIL Image with edges highlighted
        """
        return self.image.filter(ImageFilter.FIND_EDGES)
    
    def enhance_image(self, 
                     brightness: float = 1.0,
                     contrast: float = 1.0,
                     sharpness: float = 1.0) -> Image.Image:
        """
        Enhance image quality.
        
        Args:
            brightness: Brightness factor (0.0 to 10.0)
            contrast: Contrast factor (0.0 to 10.0)
            sharpness: Sharpness factor (0.0 to 10.0)
        
        Returns:
            Enhanced PIL Image
        """
        img = self.image.copy()
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(contrast)
        
        if sharpness != 1.0:
            enhancer = ImageEnhancer.Sharpness(img)
            img = enhancer.enhance(sharpness)
        
        return img
    
    def convert_format(self, output_format: str = 'PNG') -> bytes:
        """
        Convert image to different format.
        
        Args:
            output_format: Output format (PNG, JPEG, BMP, TIFF)
        
        Returns:
            Image bytes in new format
        """
        buffer = io.BytesIO()
        
        img = self.image
        if output_format.upper() == 'JPEG' and img.mode == 'RGBA':
            img = img.convert('RGB')
        
        img.save(buffer, format=output_format.upper())
        return buffer.getvalue()
    
    def get_image_histogram(self) -> Dict[str, List[int]]:
        """
        Get color histogram of the image.
        
        Returns:
            Dictionary containing histogram data for each channel.
        """
        histogram_data = {}
        
        # Get histogram for each channel
        for band_name, band in zip(['R', 'G', 'B'], self.image.split()[:3]):
            histogram_data[band_name] = list(band.histogram())
        
        return histogram_data
    
    def analyze_image_content(self) -> Dict[str, Any]:
        """
        Perform basic analysis of image content.
        
        Returns:
            Dictionary containing image analysis results.
        """
        analysis = {
            'size': self.size,
            'format': self.format,
            'mode': self.mode,
            'aspect_ratio': self.size[0] / self.size[1] if self.size[1] > 0 else 0,
            'dominant_colors': self._get_dominant_colors(),
            'brightness': self._calculate_brightness(),
            'is_color': self.mode in ('RGB', 'RGBA', 'P'),
            'has_transparency': self.mode in ('RGBA', 'LA', 'P') and 'transparency' in self.image.info
        }
        
        return analysis
    
    def _get_dominant_colors(self, n_colors: int = 5) -> List[Tuple[int, int, int]]:
        """
        Get dominant colors in the image.
        
        Args:
            n_colors: Number of dominant colors to extract
        
        Returns:
            List of RGB tuples
        """
        try:
            img = self.image.convert('RGB')
            img.thumbnail((200, 200))  # Resize for faster processing
            
            # Get colors and their frequency
            colors = img.getcolors(256 * 256)
            if colors:
                # Sort by frequency and return top colors
                colors.sort(reverse=True, key=lambda x: x[0])
                return [color[1] for color in colors[:n_colors]]
            
            return []
            
        except Exception as e:
            logger.error(f"Failed to get dominant colors: {e}")
            return []
    
    def _calculate_brightness(self) -> float:
        """
        Calculate average brightness of the image.
        
        Returns:
            Average brightness (0-255)
        """
        grayscale = self.image.convert('L')
        histogram = grayscale.histogram()
        
        total_pixels = sum(histogram)
        if total_pixels == 0:
            return 0.0
        
        brightness = sum(i * count for i, count in enumerate(histogram)) / total_pixels
        return brightness
    
    def to_base64(self) -> str:
        """
        Convert image to base64 string.
        
        Returns:
            Base64 encoded string
        """
        import base64
        
        buffer = io.BytesIO()
        img = self.image
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        
        img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def close(self):
        """Clean up resources."""
        if self.image:
            self.image.close()
        if self.original_image:
            self.original_image.close()
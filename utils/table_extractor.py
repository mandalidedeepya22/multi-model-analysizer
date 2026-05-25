"""
Table Extractor module for extracting tables from PDFs and images.
Converts tables to pandas DataFrames for further processing.
"""

from typing import Dict, List, Any, Optional, Union, Tuple
from pathlib import Path
import logging
import pandas as pd
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class TableExtractor:
    """
    A class to extract tables from PDFs and images.
    
    Supports:
    - Table extraction from PDFs using Camelot and pdfplumber
    - Table detection in images
    - Conversion to pandas DataFrames
    - Multiple table handling
    """
    
    def __init__(self):
        """Initialize TableExtractor."""
        self._check_dependencies()
        logger.info("TableExtractor initialized")
    
    def _check_dependencies(self):
        """Check if required dependencies are available."""
        try:
            import camelot
            self.camelot_available = True
        except ImportError:
            self.camelot_available = False
            logger.warning("Camelot not available, will use pdfplumber for table extraction")
        
        try:
            import pdfplumber
            self.pdfplumber_available = True
        except ImportError:
            self.pdfplumber_available = False
            logger.warning("pdfplumber not available")
    
    def extract_tables_from_pdf(self, 
                               pdf_path: Union[str, Path],
                               pages: Optional[List[int]] = None,
                               flavor: str = 'lattice',
                               method: str = 'auto') -> List[Dict[str, Any]]:
        """
        Extract tables from a PDF file.
        
        Args:
            pdf_path: Path to PDF file
            pages: List of page numbers to process (None for all)
            flavor: Table extraction flavor ('lattice' for bordered, 'stream' for borderless)
            method: 'camelot', 'pdfplumber', or 'auto'
        
        Returns:
            List of dictionaries containing table data and metadata
        """
        if method == 'auto':
            method = 'camelot' if self.camelot_available else 'pdfplumber'
        
        if method == 'camelot' and self.camelot_available:
            return self._extract_with_camelot(pdf_path, pages, flavor)
        elif method == 'pdfplumber' and self.pdfplumber_available:
            return self._extract_with_pdfplumber(pdf_path, pages)
        else:
            logger.error("No table extraction method available")
            return []
    
    def _extract_with_camelot(self, 
                             pdf_path: Union[str, Path],
                             pages: Optional[List[int]] = None,
                             flavor: str = 'lattice') -> List[Dict[str, Any]]:
        """Extract tables using Camelot."""
        try:
            import camelot
            
            tables = []
            
            # Format pages string for camelot
            if pages is None:
                pages_str = '1-end'
            else:
                pages_str = ','.join(str(p+1) for p in pages)  # Camelot uses 1-indexed
            
            # Try to extract tables
            try:
                camelot_tables = camelot.read_pdf(
                    str(pdf_path),
                    pages=pages_str,
                    flavor=flavor,
                    line_scale=40
                )
                
                for i, table in enumerate(camelot_tables):
                    df = table.df
                    
                    table_data = {
                        'dataframe': df,
                        'page': table.page,
                        'accuracy': table.accuracy,
                        'whitespace': table.whitespace,
                        'order': table.order,
                        'table_index': i,
                        'rows': len(df),
                        'columns': len(df.columns)
                    }
                    
                    tables.append(table_data)
                    
            except Exception as e:
                logger.warning(f"Camelot extraction failed: {e}")
            
            return tables
            
        except Exception as e:
            logger.error(f"Camelot extraction failed: {e}")
            return []
    
    def _extract_with_pdfplumber(self, 
                                pdf_path: Union[str, Path],
                                pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """Extract tables using pdfplumber."""
        try:
            import pdfplumber
            
            tables = []
            
            with pdfplumber.open(pdf_path) as pdf:
                pages_to_process = pages if pages is not None else range(len(pdf.pages))
                
                for page_num in pages_to_process:
                    if 0 <= page_num < len(pdf.pages):
                        page = pdf.pages[page_num]
                        
                        # Find tables
                        page_tables = page.find_tables()
                        
                        for table_idx, table in enumerate(page_tables):
                            # Extract table data
                            table_data = table.extract()
                            
                            if table_data and len(table_data) > 1:
                                # Convert to DataFrame
                                df = pd.DataFrame(table_data[1:], columns=table_data[0])
                                
                                table_info = {
                                    'dataframe': df,
                                    'page': page_num + 1,  # 1-indexed
                                    'table_index': table_idx,
                                    'rows': len(df),
                                    'columns': len(df.columns),
                                    'accuracy': None,
                                    'whitespace': None,
                                    'order': None
                                }
                                
                                tables.append(table_info)
            
            return tables
            
        except Exception as e:
            logger.error(f"pdfplumber extraction failed: {e}")
            return []
    
    def extract_tables_from_image(self, 
                                 image_path: Union[str, Path, bytes, Image.Image]) -> List[Dict[str, Any]]:
        """
        Extract tables from an image.
        
        Args:
            image_path: Path to image file or PIL Image
        
        Returns:
            List of dictionaries containing table data
        """
        try:
            import cv2
            
            # Load image
            if isinstance(image_path, (str, Path)):
                img = cv2.imread(str(image_path))
            elif isinstance(image_path, bytes):
                nparr = np.frombuffer(image_path, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            elif isinstance(image_path, Image.Image):
                img = cv2.cvtColor(np.array(image_path), cv2.COLOR_RGB2BGR)
            else:
                return []
            
            if img is None:
                return []
            
            # Preprocess
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            tables = []
            
            # Look for rectangular regions that might be tables
            for contour in contours:
                approx = cv2.approxPolyDP(contour, 0.01 * cv2.arcLength(contour, True), True)
                
                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(approx)
                    
                    # Filter for potential table regions
                    if w > 100 and h > 50:
                        # Extract ROI
                        roi = img[y:y+h, x:x+w]
                        
                        # Try to extract table structure
                        table_data = self._extract_table_structure(roi)
                        
                        if table_data:
                            tables.append({
                                'dataframe': table_data,
                                'x': x,
                                'y': y,
                                'width': w,
                                'height': h,
                                'source': 'image'
                            })
            
            return tables
            
        except ImportError:
            logger.warning("OpenCV not available for image table extraction")
            return []
        except Exception as e:
            logger.error(f"Image table extraction failed: {e}")
            return []
    
    def _extract_table_structure(self, img: np.ndarray) -> Optional[pd.DataFrame]:
        """
        Extract table structure from image region.
        
        Args:
            img: OpenCV image array
        
        Returns:
            pandas DataFrame if table found, None otherwise
        """
        try:
            import cv2
            
            # Convert to grayscale if needed
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img
            
            # Threshold
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
            
            # Find horizontal and vertical lines
            horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
            vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
            
            horizontal_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
            vertical_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
            
            # Combine lines
            table_structure = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0)
            _, table_structure = cv2.threshold(table_structure, 10, 255, cv2.THRESH_BINARY)
            
            # Find contours of cells
            contours, _ = cv2.findContours(table_structure, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            cells = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w > 20 and h > 20:
                    cells.append((x, y, w, h))
            
            if not cells:
                return None
            
            # Sort cells into rows and columns
            cells.sort(key=lambda c: (c[1] // 10 * 10, c[0]))
            
            # Group into rows
            rows = []
            current_row = [cells[0]]
            
            for i in range(1, len(cells)):
                if abs(cells[i][1] - current_row[-1][1]) < 10:
                    current_row.append(cells[i])
                else:
                    rows.append(current_row)
                    current_row = [cells[i]]
            
            rows.append(current_row)
            
            # Extract text from each cell (simplified)
            table_data = []
            for row in rows:
                row_data = []
                for x, y, w, h in row:
                    # Extract text from cell (would need OCR here)
                    row_data.append("")  # Placeholder
                table_data.append(row_data)
            
            if table_data:
                return pd.DataFrame(table_data)
            
            return None
            
        except Exception as e:
            logger.error(f"Table structure extraction failed: {e}")
            return None
    
    def clean_table_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and standardize table data.
        
        Args:
            df: Raw DataFrame
        
        Returns:
            Cleaned DataFrame
        """
        # Make a copy
        cleaned_df = df.copy()
        
        # Remove completely empty rows and columns
        cleaned_df = cleaned_df.dropna(how='all', axis=0)
        cleaned_df = cleaned_df.dropna(how='all', axis=1)
        
        # Strip whitespace from string columns
        for col in cleaned_df.columns:
            if cleaned_df[col].dtype == object:
                cleaned_df[col] = cleaned_df[col].str.strip()
        
        # Replace NaN with empty string
        cleaned_df = cleaned_df.fillna('')
        
        # Try to convert numeric columns
        for col in cleaned_df.columns:
            try:
                cleaned_df[col] = pd.to_numeric(cleaned_df[col])
            except (ValueError, TypeError):
                pass
        
        return cleaned_df
    
    def tables_to_excel(self, 
                       tables: List[Dict[str, Any]],
                       output_path: Union[str, Path]) -> bool:
        """
        Export tables to Excel file.
        
        Args:
            tables: List of table dictionaries
            output_path: Path to output Excel file
        
        Returns:
            True if successful
        """
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                for i, table in enumerate(tables):
                    df = table.get('dataframe')
                    if df is not None:
                        sheet_name = f"Table_{i+1}"
                        df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            logger.info(f"Exported {len(tables)} tables to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export tables to Excel: {e}")
            return False
    
    def tables_to_csv(self, 
                     tables: List[Dict[str, Any]],
                     output_dir: Union[str, Path]) -> List[str]:
        """
        Export tables to CSV files.
        
        Args:
            tables: List of table dictionaries
            output_dir: Directory to save CSV files
        
        Returns:
            List of paths to created CSV files
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            csv_paths = []
            
            for i, table in enumerate(tables):
                df = table.get('dataframe')
                if df is not None:
                    csv_path = output_dir / f"table_{i+1}.csv"
                    df.to_csv(csv_path, index=False)
                    csv_paths.append(str(csv_path))
            
            logger.info(f"Exported {len(tables)} tables to CSV files")
            return csv_paths
            
        except Exception as e:
            logger.error(f"Failed to export tables to CSV: {e}")
            return []
    
    def get_table_summary(self, tables: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get summary information about extracted tables.
        
        Args:
            tables: List of table dictionaries
        
        Returns:
            Dictionary containing table summary
        """
        summary = {
            'total_tables': len(tables),
            'tables': []
        }
        
        for i, table in enumerate(tables):
            df = table.get('dataframe')
            if df is not None:
                table_info = {
                    'index': i,
                    'page': table.get('page', 'N/A'),
                    'rows': len(df),
                    'columns': len(df.columns),
                    'shape': f"{len(df)}x{len(df.columns)}",
                    'accuracy': table.get('accuracy', 'N/A'),
                    'has_headers': not all(str(col).startswith('Unnamed:') for col in df.columns)
                }
                summary['tables'].append(table_info)
        
        return summary
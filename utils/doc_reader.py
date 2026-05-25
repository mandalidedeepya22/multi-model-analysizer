"""
Document Reader module for processing Word documents (.docx) and text files.
Handles various document formats and extracts content.
"""

from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import logging
import json

logger = logging.getLogger(__name__)


class DocReader:
    """
    A class to read and extract content from Word documents and text files.
    
    Supports:
    - .docx files (Microsoft Word)
    - .txt files (plain text)
    - Basic formatting preservation
    - Metadata extraction
    """
    
    SUPPORTED_FORMATS = {'.docx', '.txt', '.text', '.md', '.markdown'}
    
    def __init__(self, file_path: Union[str, Path]):
        """
        Initialize DocReader with a document file path.
        
        Args:
            file_path: Path to the document file
        """
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"Document file not found: {file_path}")
        
        self.file_type = self.file_path.suffix.lower()
        if self.file_type not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported file type: {self.file_type}")
        
        self.content = None
        self.metadata = {}
        
        logger.info(f"DocReader initialized for {file_path} (type: {self.file_type})")
    
    def extract_text(self) -> str:
        """
        Extract text from the document.
        
        Returns:
            Extracted text content
        """
        if self.file_type == '.docx':
            self.content = self._extract_from_docx()
        elif self.file_type in {'.txt', '.text', '.md', '.markdown'}:
            self.content = self._extract_from_text()
        else:
            self.content = ""
        
        return self.content or ""
    
    def _extract_from_docx(self) -> str:
        """
        Extract text from a .docx file.
        
        Returns:
            Extracted text
        """
        try:
            from docx import Document
            
            doc = Document(self.file_path)
            
            paragraphs = []
            tables_text = []
            
            # Extract paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text.strip())
            
            # Extract tables
            for table_idx, table in enumerate(doc.tables):
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(row_data)
                
                if table_data:
                    tables_text.append(f"\n--- Table {table_idx + 1} ---")
                    for row in table_data:
                        tables_text.append(" | ".join(row))
            
            # Combine content
            content = "\n\n".join(paragraphs)
            if tables_text:
                content += "\n\n" + "\n".join(tables_text)
            
            return content
            
        except ImportError:
            logger.error("python-docx not installed")
            return ""
        except Exception as e:
            logger.error(f"Failed to extract from DOCX: {e}")
            return ""
    
    def _extract_from_text(self) -> str:
        """
        Extract text from a plain text file.
        
        Returns:
            File content as string
        """
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(self.file_path, 'r', encoding='latin-1') as f:
                    return f.read()
            except Exception as e:
                logger.error(f"Failed to read text file: {e}")
                return ""
        except Exception as e:
            logger.error(f"Failed to read text file: {e}")
            return ""
    
    def extract_metadata(self) -> Dict[str, Any]:
        """
        Extract metadata from the document.
        
        Returns:
            Dictionary containing document metadata
        """
        metadata = {
            'filename': self.file_path.name,
            'file_type': self.file_type,
            'file_size': self.file_path.stat().st_size,
            'file_path': str(self.file_path.absolute())
        }
        
        if self.file_type == '.docx':
            try:
                from docx import Document
                
                doc = Document(self.file_path)
                
                # Count elements
                metadata['paragraph_count'] = len(doc.paragraphs)
                metadata['table_count'] = len(doc.tables)
                
                # Extract core properties if available
                if doc.core_properties:
                    props = doc.core_properties
                    metadata.update({
                        'title': props.title or 'N/A',
                        'author': props.author or 'N/A',
                        'subject': props.subject or 'N/A',
                        'created': str(props.created) if props.created else 'N/A',
                        'modified': str(props.modified) if props.modified else 'N/A',
                        'keywords': props.keywords or 'N/A'
                    })
                
            except Exception as e:
                logger.error(f"Failed to extract DOCX metadata: {e}")
        
        elif self.file_type in {'.txt', '.text', '.md', '.markdown'}:
            # For text files, provide basic stats
            content = self.content or self.extract_text()
            lines = content.split('\n')
            words = content.split()
            
            metadata.update({
                'line_count': len(lines),
                'word_count': len(words),
                'character_count': len(content),
                'encoding': 'utf-8'
            })
        
        self.metadata = metadata
        return metadata
    
    def extract_with_structure(self) -> Dict[str, Any]:
        """
        Extract content with structural information.
        
        Returns:
            Dictionary containing structured content
        """
        structure = {
            'content': '',
            'sections': [],
            'tables': [],
            'metadata': {}
        }
        
        if self.file_type == '.docx':
            try:
                from docx import Document
                from docx.enum.style import WD_STYLE_TYPE
                
                doc = Document(self.file_path)
                
                sections = []
                current_section = None
                content_parts = []
                
                for para in doc.paragraphs:
                    if not para.text.strip():
                        continue
                    
                    # Check if this is a heading
                    is_heading = False
                    heading_level = None
                    
                    if para.style and para.style.type == WD_STYLE_TYPE.PARAGRAPH:
                        style_name = para.style.name.lower()
                        if 'heading' in style_name:
                            is_heading = True
                            # Extract heading level
                            if '1' in style_name:
                                heading_level = 1
                            elif '2' in style_name:
                                heading_level = 2
                            elif '3' in style_name:
                                heading_level = 3
                            else:
                                heading_level = 4
                    
                    if is_heading:
                        # Save previous section if exists
                        if current_section:
                            sections.append(current_section)
                        
                        current_section = {
                            'title': para.text.strip(),
                            'level': heading_level,
                            'content': []
                        }
                        content_parts.append(f"\n{'#' * (heading_level or 1)} {para.text.strip()}\n")
                    else:
                        if current_section:
                            current_section['content'].append(para.text.strip())
                        content_parts.append(para.text.strip())
                
                # Don't forget the last section
                if current_section:
                    sections.append(current_section)
                
                # Extract tables
                tables = []
                for table in doc.tables:
                    table_data = []
                    for row in table.rows:
                        row_data = [cell.text.strip() for cell in row.cells]
                        table_data.append(row_data)
                    tables.append(table_data)
                
                structure['content'] = '\n\n'.join(content_parts)
                structure['sections'] = sections
                structure['tables'] = tables
                structure['metadata'] = self.extract_metadata()
                
            except Exception as e:
                logger.error(f"Failed to extract structured content: {e}")
                structure['content'] = self.extract_text()
                structure['metadata'] = self.extract_metadata()
        
        else:
            # For text files
            content = self.extract_text()
            structure['content'] = content
            structure['metadata'] = self.extract_metadata()
        
        return structure
    
    def get_word_document_object(self):
        """
        Get the raw Document object for advanced processing.
        
        Returns:
            Document object or None if not a .docx file
        """
        if self.file_type != '.docx':
            return None
        
        try:
            from docx import Document
            return Document(self.file_path)
        except Exception as e:
            logger.error(f"Failed to get Document object: {e}")
            return None
    
    def extract_images_from_docx(self) -> List[Dict[str, Any]]:
        """
        Extract images from a .docx file.
        
        Returns:
            List of dictionaries containing image information
        """
        if self.file_type != '.docx':
            return []
        
        images = []
        
        try:
            import zipfile
            from PIL import Image
            import io
            
            # DOCX files are ZIP archives
            with zipfile.ZipFile(self.file_path, 'r') as zip_ref:
                # List all files in the archive
                for file_path in zip_ref.namelist():
                    # Images are typically in word/media/
                    if 'media/' in file_path:
                        # Extract image data
                        image_data = zip_ref.read(file_path)
                        
                        try:
                            img = Image.open(io.BytesIO(image_data))
                            images.append({
                                'filename': file_path.split('/')[-1],
                                'format': img.format,
                                'size': img.size,
                                'mode': img.mode,
                                'data': image_data
                            })
                        except Exception as e:
                            logger.warning(f"Failed to process image {file_path}: {e}")
        
        except Exception as e:
            logger.error(f"Failed to extract images from DOCX: {e}")
        
        return images
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert document to dictionary representation.
        
        Returns:
            Dictionary containing all document information
        """
        return {
            'file_path': str(self.file_path),
            'file_type': self.file_type,
            'content': self.content or self.extract_text(),
            'metadata': self.extract_metadata(),
            'structure': self.extract_with_structure()
        }
    
    def save_extracted_text(self, output_path: Union[str, Path]) -> bool:
        """
        Save extracted text to a file.
        
        Args:
            output_path: Path to save the text file
        
        Returns:
            True if successful
        """
        try:
            content = self.content or self.extract_text()
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            logger.info(f"Saved extracted text to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save extracted text: {e}")
            return False
    
    def close(self):
        """Clean up resources."""
        self.content = None
        self.metadata = {}
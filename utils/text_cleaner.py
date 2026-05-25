"""
Text Cleaner module for preprocessing and cleaning extracted text.
Handles various text cleaning operations for better NLP processing.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class TextCleaner:
    """
    A class to clean and preprocess text extracted from documents.
    
    Supports:
    - Removal of special characters and whitespace normalization
    - Text normalization and standardization
    - Handling of OCR errors and artifacts
    - Unicode normalization
    """
    
    def __init__(self):
        """Initialize TextCleaner with common patterns."""
        # Common OCR errors and their corrections
        self.ocr_corrections = {
            'rn': 'm',
            'cl': 'd',
            'ii': 'h',
            'Ii': 'H',
            '0': 'O',  # Be careful with this one
            'l': 'I',  # Be careful with this one
            'S': '5',  # Context dependent
            'z': '2',  # Context dependent
        }
        
        # Common patterns to remove
        self.page_header_footer_pattern = re.compile(
            r'(?m)^(Page\s+\d+|\d+\s+Page|-\s*\d+\s*-|\.{3,}|\*{3,})$'
        )
        
        # Multiple whitespace pattern
        self.whitespace_pattern = re.compile(r'\s+')
        
        # Non-ASCII characters pattern
        self.non_ascii_pattern = re.compile(r'[^\x00-\x7F]+')
        
        # URLs pattern
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        
        # Email pattern
        self.email_pattern = re.compile(r'\S+@\S+\.\S+')
        
        # Numbers pattern
        self.number_pattern = re.compile(r'\b\d+\b')
        
        logger.info("TextCleaner initialized")
    
    def clean_text(self, 
                  text: str,
                  remove_special_chars: bool = True,
                  normalize_whitespace: bool = True,
                  remove_page_numbers: bool = True,
                  fix_ocr_errors: bool = True,
                  remove_non_ascii: bool = False,
                  lowercase: bool = False) -> str:
        """
        Clean text with various options.
        
        Args:
            text: Input text to clean
            remove_special_chars: Remove special characters
            normalize_whitespace: Normalize whitespace
            remove_page_numbers: Remove page numbers and headers/footers
            fix_ocr_errors: Fix common OCR errors
            remove_non_ascii: Remove non-ASCII characters
            lowercase: Convert to lowercase
        
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        cleaned = text
        
        # Fix common OCR errors
        if fix_ocr_errors:
            cleaned = self._fix_ocr_errors(cleaned)
        
        # Remove page headers and footers
        if remove_page_numbers:
            cleaned = self._remove_page_artifacts(cleaned)
        
        # Remove non-ASCII characters
        if remove_non_ascii:
            cleaned = self.non_ascii_pattern.sub('', cleaned)
        
        # Remove special characters (but preserve basic punctuation)
        if remove_special_chars:
            cleaned = self._remove_special_characters(cleaned)
        
        # Normalize whitespace
        if normalize_whitespace:
            cleaned = self._normalize_whitespace(cleaned)
        
        # Convert to lowercase if requested
        if lowercase:
            cleaned = cleaned.lower()
        
        return cleaned.strip()
    
    def _fix_ocr_errors(self, text: str) -> str:
        """
        Fix common OCR errors.
        
        Args:
            text: Input text
        
        Returns:
            Text with OCR errors fixed
        """
        # Fix common OCR mistakes
        # Be careful not to over-correct
        
        # Fix common word patterns
        corrections = [
            (r'\bthe\s+([a-z])\1\b', r'the \1\1'),  # "the m" -> "the mm" (rare)
            (r'\bI\s+am\b', 'I am'),  # Ensure proper spacing
            (r'\b(\w+)\s*\1\b', r'\1'),  # Remove duplicate words
        ]
        
        for pattern, replacement in corrections:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def _remove_page_artifacts(self, text: str) -> str:
        """
        Remove page numbers, headers, and footers.
        
        Args:
            text: Input text
        
        Returns:
            Text with page artifacts removed
        """
        # Remove page header/footer patterns
        text = self.page_header_footer_pattern.sub('', text)
        
        # Remove standalone page numbers
        text = re.sub(r'(?m)^(\d+)\s*$', '', text)
        
        # Remove "Page X of Y" patterns
        text = re.sub(r'(?i)page\s+\d+(\s+of\s+\d+)?', '', text)
        
        return text
    
    def _remove_special_characters(self, text: str) -> str:
        """
        Remove special characters while preserving basic punctuation.
        
        Args:
            text: Input text
        
        Returns:
            Text with special characters removed
        """
        # Remove special characters but keep basic punctuation
        # Keep: . , ! ? ; : ' " - ( ) [ ] { } / \ @ # $ % & * + = < > | ~ ` ^ _
        
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Remove multiple consecutive special characters
        text = re.sub(r'([!?.]){2,}', r'\1', text)  # "!!!" -> "!"
        
        return text
    
    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace.
        
        Args:
            text: Input text
        
        Returns:
            Text with normalized whitespace
        """
        # Replace tabs and newlines with spaces (but preserve paragraph breaks)
        lines = text.split('\n')
        
        normalized_lines = []
        for line in lines:
            # Normalize whitespace within line
            line = self.whitespace_pattern.sub(' ', line).strip()
            normalized_lines.append(line)
        
        # Join lines, preserving paragraph breaks (empty lines)
        result = []
        prev_empty = False
        
        for line in normalized_lines:
            if not line:
                if not prev_empty:
                    result.append('')
                prev_empty = True
            else:
                result.append(line)
                prev_empty = False
        
        return '\n'.join(result)
    
    def extract_structured_info(self, text: str) -> Dict[str, Any]:
        """
        Extract structured information from text.
        
        Args:
            text: Input text
        
        Returns:
            Dictionary containing extracted information
        """
        info = {
            'dates': [],
            'emails': [],
            'urls': [],
            'phone_numbers': [],
            'monetary_values': [],
            'percentages': [],
            'measurements': []
        }
        
        # Extract dates (various formats)
        date_patterns = [
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',  # MM/DD/YYYY or DD/MM/YYYY
            r'\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',    # YYYY/MM/DD
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b',
            r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b'
        ]
        
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            info['dates'].extend(matches)
        
        # Extract emails
        info['emails'] = self.email_pattern.findall(text)
        
        # Extract URLs
        info['urls'] = self.url_pattern.findall(text)
        
        # Extract phone numbers
        phone_pattern = r'\b(\+?\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b'
        info['phone_numbers'] = re.findall(phone_pattern, text)
        
        # Extract monetary values
        money_pattern = r'\$[\d,]+(?:\.\d{2})?'
        info['monetary_values'] = re.findall(money_pattern, text)
        
        # Extract percentages
        percentage_pattern = r'\b\d+(?:\.\d+)?%'
        info['percentages'] = re.findall(percentage_pattern, text)
        
        # Extract measurements
        measurement_pattern = r'\b\d+(?:\.\d+)?\s*(?:kg|g|mg|lb|oz|m|cm|mm|km|mi|ft|in|L|ml|gal)\b'
        info['measurements'] = re.findall(measurement_pattern, text, re.IGNORECASE)
        
        return info
    
    def split_into_paragraphs(self, text: str, min_length: int = 50) -> List[str]:
        """
        Split text into paragraphs.
        
        Args:
            text: Input text
            min_length: Minimum paragraph length
        
        Returns:
            List of paragraphs
        """
        # Split by double newlines or multiple spaces
        paragraphs = re.split(r'\n\s*\n|\n(?=\n)', text)
        
        # Filter out short paragraphs
        paragraphs = [p.strip() for p in paragraphs if len(p.strip()) >= min_length]
        
        return paragraphs
    
    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
        
        Returns:
            List of sentences
        """
        # Simple sentence splitting
        # Handle common abbreviations
        abbreviations = r'(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|Inc|Ltd|Co|Corp|St|Ave|Blvd|Rd|Mt|Ft|Gov|Pres|Gen|Col|Capt|Lt|Sgt|Cpl|Pvt|Hon|Rev|Sen|Rep|Amb|Sec|Treas|Atty|Asst|Assoc|Vice|Chair|CEO|CFO|COO|CTO|CIO)'
        
        # Split on sentence boundaries
        sentences = re.split(
            r'(?<=[.!?])\s+(?=[A-Z])',
            text
        )
        
        # Clean up sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def remove_stop_words(self, text: str) -> str:
        """
        Remove common stop words from text.
        
        Args:
            text: Input text
        
        Returns:
            Text with stop words removed
        """
        # Common English stop words
        stop_words = {
            'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'it', 'this', 'that', 'was', 'were',
            'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'shall', 'can',
            'not', 'no', 'nor', 'so', 'if', 'then', 'than', 'too', 'very',
            'just', 'about', 'above', 'after', 'again', 'all', 'also', 'am',
            'any', 'are', 'as', 'at', 'because', 'before', 'below', 'between',
            'both', 'during', 'each', 'few', 'further', 'get', 'got', 'here',
            'her', 'him', 'his', 'how', 'into', 'its', 'me', 'more', 'most',
            'my', 'never', 'now', 'only', 'other', 'our', 'out', 'over', 'own',
            'same', 'she', 'some', 'such', 'take', 'these', 'they', 'those',
            'through', 'under', 'until', 'up', 'very', 'we', 'what', 'when',
            'where', 'which', 'while', 'who', 'whom', 'why', 'you', 'your'
        }
        
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in stop_words]
        
        return ' '.join(filtered_words)
    
    def get_text_statistics(self, text: str) -> Dict[str, Any]:
        """
        Get statistics about the text.
        
        Args:
            text: Input text
        
        Returns:
            Dictionary containing text statistics
        """
        if not text:
            return {
                'characters': 0,
                'characters_no_spaces': 0,
                'words': 0,
                'sentences': 0,
                'paragraphs': 0,
                'avg_word_length': 0,
                'avg_sentence_length': 0,
                'unique_words': 0,
                'lexical_diversity': 0
            }
        
        words = text.split()
        sentences = self.split_into_sentences(text)
        paragraphs = self.split_into_paragraphs(text, min_length=1)
        
        word_lengths = [len(word) for word in words if word]
        avg_word_length = sum(word_lengths) / len(word_lengths) if word_lengths else 0
        
        sentence_lengths = [len(s.split()) for s in sentences if s]
        avg_sentence_length = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0
        
        unique_words = set(word.lower() for word in words if word)
        lexical_diversity = len(unique_words) / len(words) if words else 0
        
        return {
            'characters': len(text),
            'characters_no_spaces': len(text.replace(' ', '')),
            'words': len(words),
            'sentences': len(sentences),
            'paragraphs': len(paragraphs),
            'avg_word_length': round(avg_word_length, 2),
            'avg_sentence_length': round(avg_sentence_length, 2),
            'unique_words': len(unique_words),
            'lexical_diversity': round(lexical_diversity, 4)
        }
    
    def normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode characters.
        
        Args:
            text: Input text
        
        Returns:
            Unicode-normalized text
        """
        import unicodedata
        
        # Normalize to NFC form (Canonical Decomposition, followed by Canonical Composition)
        normalized = unicodedata.normalize('NFC', text)
        
        return normalized
    
    def remove_hyperlinks(self, text: str) -> str:
        """
        Remove hyperlinks from text.
        
        Args:
            text: Input text
        
        Returns:
            Text with hyperlinks removed
        """
        return self.url_pattern.sub('', text)
    
    def extract_numbers(self, text: str) -> List[float]:
        """
        Extract all numbers from text.
        
        Args:
            text: Input text
        
        Returns:
            List of numbers
        """
        numbers = []
        
        # Find all numbers (integers and decimals)
        pattern = r'\b\d+(?:\.\d+)?\b'
        matches = re.findall(pattern, text)
        
        for match in matches:
            try:
                numbers.append(float(match))
            except ValueError:
                pass
        
        return numbers
    
    def clean_for_nlp(self, text: str) -> str:
        """
        Clean text specifically for NLP processing.
        
        Args:
            text: Input text
        
        Returns:
            Cleaned text optimized for NLP
        """
        # Apply comprehensive cleaning
        cleaned = self.clean_text(
            text,
            remove_special_chars=True,
            normalize_whitespace=True,
            remove_page_numbers=True,
            fix_ocr_errors=True,
            remove_non_ascii=False,
            lowercase=False
        )
        
        # Additional NLP-specific cleaning
        cleaned = self.remove_hyperlinks(cleaned)
        cleaned = self.normalize_unicode(cleaned)
        
        return cleaned
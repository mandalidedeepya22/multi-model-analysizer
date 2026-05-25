"""
Document Analysis Model module for AI-powered document understanding.
Provides summarization, entity recognition, sentiment analysis, and topic extraction.
"""

from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
import logging
import re
import json
from collections import Counter
import numpy as np

logger = logging.getLogger(__name__)


class DocumentAnalyzer:
    """
    AI-powered document analysis engine.
    
    Provides:
    - Text summarization (extractive and abstractive)
    - Named Entity Recognition (NER)
    - Sentiment analysis
    - Topic extraction
    - Keyword extraction
    - Document insights generation
    """
    
    def __init__(self, 
                 model_name: str = 'bert-base-uncased',
                 use_gpu: bool = False,
                 max_length: int = 512):
        """
        Initialize Document Analyzer.
        
        Args:
            model_name: HuggingFace model name for NLP tasks
            use_gpu: Whether to use GPU acceleration
            max_length: Maximum sequence length for models
        """
        self.model_name = model_name
        self.use_gpu = use_gpu and self._check_gpu_available()
        self.max_length = max_length
        
        # Model caches
        self._summarizer = None
        self._ner_pipeline = None
        self._sentiment_pipeline = None
        self._embedder = None
        
        # Check available libraries
        self._check_dependencies()
        
        logger.info(f"DocumentAnalyzer initialized (GPU: {self.use_gpu})")
    
    def _check_gpu_available(self) -> bool:
        """Check if GPU is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def _check_dependencies(self):
        """Check if required dependencies are available."""
        self.transformers_available = False
        self.spacy_available = False
        self.nltk_available = False
        
        try:
            import transformers
            self.transformers_available = True
        except ImportError:
            logger.warning("Transformers library not available")
        
        try:
            import spacy
            self.spacy_available = True
        except ImportError:
            logger.warning("spaCy not available")
        
        try:
            import nltk
            self.nltk_available = True
        except ImportError:
            logger.warning("NLTK not available")
    
    def _get_summarizer(self):
        """Get or create summarizer pipeline."""
        if self._summarizer is None and self.transformers_available:
            try:
                from transformers import pipeline
                
                self._summarizer = pipeline(
                    "summarization",
                    model="facebook/bart-large-cnn",
                    device=0 if self.use_gpu else -1
                )
            except Exception as e:
                logger.error(f"Failed to load summarizer: {e}")
        
        return self._summarizer
    
    def _get_ner_pipeline(self):
        """Get or create NER pipeline."""
        if self._ner_pipeline is None and self.transformers_available:
            try:
                from transformers import pipeline
                
                self._ner_pipeline = pipeline(
                    "ner",
                    model="dbmdz/bert-large-cased-finetuned-conll03-english",
                    aggregation_strategy="simple",
                    device=0 if self.use_gpu else -1
                )
            except Exception as e:
                logger.error(f"Failed to load NER pipeline: {e}")
        
        return self._ner_pipeline
    
    def _get_sentiment_pipeline(self):
        """Get or create sentiment analysis pipeline."""
        if self._sentiment_pipeline is None and self.transformers_available:
            try:
                from transformers import pipeline
                
                self._sentiment_pipeline = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english",
                    device=0 if self.use_gpu else -1
                )
            except Exception as e:
                logger.error(f"Failed to load sentiment pipeline: {e}")
        
        return self._sentiment_pipeline
    
    def _get_embedder(self):
        """Get or create sentence embedder."""
        if self._embedder is None and self.transformers_available:
            try:
                from sentence_transformers import SentenceTransformer
                
                self._embedder = SentenceTransformer('all-MiniLM-L6-v2')
                if self.use_gpu:
                    self._embedder = self._embedder.to('cuda')
            except Exception as e:
                logger.error(f"Failed to load embedder: {e}")
        
        return self._embedder
    
    def analyze_document(self, text: str) -> Dict[str, Any]:
        """
        Perform comprehensive analysis on a document.
        
        Args:
            text: Document text content
        
        Returns:
            Dictionary containing all analysis results
        """
        if not text or len(text.strip()) < 10:
            return self._empty_analysis()
        
        analysis = {
            'summary': self.generate_summary(text),
            'bullet_summary': self.generate_bullet_summary(text),
            'keywords': self.extract_keywords(text),
            'entities': self.extract_entities(text),
            'sentiment': self.analyze_sentiment(text),
            'topics': self.extract_topics(text),
            'insights': self.generate_insights(text),
            'text_stats': self._get_text_statistics(text)
        }
        
        return analysis
    
    def generate_summary(self, text: str, max_length: int = 150) -> str:
        """
        Generate a concise summary of the document.
        
        Args:
            text: Input text
            max_length: Maximum summary length
        
        Returns:
            Summary text
        """
        if not text or len(text.strip()) < 50:
            return text or ""
        
        # Use model-based summarization if available
        summarizer = self._get_summarizer()
        if summarizer and len(text) > 200:
            try:
                # Truncate if too long
                if len(text) > self.max_length * 4:
                    text = text[:self.max_length * 4]
                
                summary = summarizer(text, max_length=max_length, min_length=30, do_sample=False)
                if summary and len(summary) > 0:
                    return summary[0]['summary_text']
            except Exception as e:
                logger.warning(f"Model summarization failed, using extractive: {e}")
        
        # Fallback to extractive summarization
        return self._extractive_summary(text, max_length)
    
    def _extractive_summary(self, text: str, max_length: int = 150) -> str:
        """
        Generate extractive summary using text ranking.
        
        Args:
            text: Input text
            max_length: Maximum summary length
        
        Returns:
            Extractive summary
        """
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if len(sentences) <= 2:
            return text
        
        # Score sentences based on word frequency and position
        word_freq = self._get_word_frequency(text)
        
        sentence_scores = []
        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                continue
            
            # Word frequency score
            words = sentence.lower().split()
            freq_score = sum(word_freq.get(word, 0) for word in words) / max(len(words), 1)
            
            # Position score (first sentences are often important)
            position_score = 1.0 / (i + 1)
            
            # Length score (prefer medium-length sentences)
            length_score = 1.0 if 10 < len(words) < 30 else 0.5
            
            total_score = freq_score * 0.5 + position_score * 0.3 + length_score * 0.2
            sentence_scores.append((sentence, total_score))
        
        # Select top sentences
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Take top 3 sentences or until max_length
        summary_sentences = []
        current_length = 0
        
        for sentence, score in sentence_scores:
            if current_length + len(sentence) > max_length:
                break
            summary_sentences.append(sentence)
            current_length += len(sentence)
            
            if len(summary_sentences) >= 3:
                break
        
        # Maintain original order
        summary_sentences.sort(key=lambda s: text.find(s))
        
        return ' '.join(summary_sentences)
    
    def generate_bullet_summary(self, text: str, n_points: int = 5) -> List[str]:
        """
        Generate bullet-point summary.
        
        Args:
            text: Input text
            n_points: Number of bullet points
        
        Returns:
            List of bullet point strings
        """
        if not text:
            return []
        
        # Get full summary first
        full_summary = self.generate_summary(text, max_length=300)
        
        # Split summary into points
        sentences = self._split_sentences(full_summary)
        
        # If we have enough sentences, use them
        if len(sentences) >= n_points:
            return sentences[:n_points]
        
        # Otherwise, extract key sentences from original text
        sentences = self._split_sentences(text)
        
        # Score and select sentences
        word_freq = self._get_word_frequency(text)
        scored_sentences = []
        
        for sentence in sentences:
            if not sentence.strip() or len(sentence) < 20:
                continue
            
            words = sentence.lower().split()
            score = sum(word_freq.get(word, 0) for word in words) / max(len(words), 1)
            scored_sentences.append((sentence, score))
        
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        # Return top n_points
        bullet_points = [sent for sent, score in scored_sentences[:n_points]]
        
        return bullet_points
    
    def extract_keywords(self, text: str, n_keywords: int = 10) -> List[str]:
        """
        Extract key keywords from the document.
        
        Args:
            text: Input text
            n_keywords: Number of keywords to extract
        
        Returns:
            List of keywords
        """
        if not text:
            return []
        
        # Use YAKE-like algorithm for keyword extraction
        words = text.lower().split()
        
        # Remove stop words and short words
        stop_words = self._get_stop_words()
        filtered_words = [
            word for word in words 
            if len(word) > 2 and word not in stop_words and word.isalpha()
        ]
        
        # Calculate word frequency
        word_freq = Counter(filtered_words)
        
        # Calculate word position (earlier words are more important)
        word_positions = {}
        for i, word in enumerate(filtered_words):
            if word not in word_positions:
                word_positions[word] = i
        
        # Score words
        word_scores = {}
        for word, freq in word_freq.items():
            position_score = 1.0 / (word_positions[word] + 1)
            length_score = min(len(word) / 10, 1.0)  # Prefer longer words
            
            score = freq * 0.5 + position_score * 0.3 + length_score * 0.2
            word_scores[word] = score
        
        # Sort by score and return top keywords
        sorted_keywords = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [keyword for keyword, score in sorted_keywords[:n_keywords]]
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from the document.
        
        Args:
            text: Input text
        
        Returns:
            Dictionary mapping entity types to lists of entities
        """
        entities = {
            'PERSON': [],
            'ORG': [],
            'LOC': [],
            'DATE': [],
            'TIME': [],
            'MONEY': [],
            'PERCENT': [],
            'NUM': [],
            'MISC': []
        }
        
        # Use model-based NER if available
        ner_pipeline = self._get_ner_pipeline()
        if ner_pipeline:
            try:
                if len(text) > self.max_length * 4:
                    text = text[:self.max_length * 4]
                
                ner_results = ner_pipeline(text)
                
                for result in ner_results:
                    entity_text = result['word'].strip()
                    entity_type = result['entity_group'].upper()
                    
                    # Map to our entity types
                    if entity_type in entities:
                        if entity_text not in entities[entity_type]:
                            entities[entity_type].append(entity_text)
            except Exception as e:
                logger.warning(f"Model NER failed: {e}")
        
        # Fallback to regex-based extraction
        entities = self._extract_entities_regex(text, entities)
        
        return entities
    
    def _extract_entities_regex(self, text: str, entities: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """
        Extract entities using regex patterns (fallback).
        
        Args:
            text: Input text
            entities: Existing entities dictionary
        
        Returns:
            Updated entities dictionary
        """
        # Date patterns
        date_patterns = [
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',
            r'\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b'
        ]
        
        for pattern in date_patterns:
            dates = re.findall(pattern, text, re.IGNORECASE)
            entities['DATE'].extend(dates)
        
        # Money patterns
        money_pattern = r'\$[\d,]+(?:\.\d{2})?'
        money = re.findall(money_pattern, text)
        entities['MONEY'].extend(money)
        
        # Percentage patterns
        percent_pattern = r'\b\d+(?:\.\d+)?%'
        percents = re.findall(percent_pattern, text)
        entities['PERCENT'].extend(percents)
        
        # Number patterns
        num_pattern = r'\b\d+(?:\.\d+)?\b'
        numbers = re.findall(num_pattern, text)
        entities['NUM'].extend(numbers[:20])  # Limit numbers
        
        # Remove duplicates
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of the document.
        
        Args:
            text: Input text
        
        Returns:
            Dictionary containing sentiment analysis results
        """
        sentiment_result = {
            'overall': 'neutral',
            'score': 0.5,
            'positive_score': 0.5,
            'negative_score': 0.5,
            'label': 'NEUTRAL'
        }
        
        # Use model-based sentiment analysis if available
        sentiment_pipeline = self._get_sentiment_pipeline()
        if sentiment_pipeline:
            try:
                # Analyze in chunks if text is long
                if len(text) > self.max_length * 4:
                    sentences = self._split_sentences(text)
                    chunk_size = self.max_length // 10
                    
                    chunks = []
                    current_chunk = ""
                    
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) < chunk_size:
                            current_chunk += " " + sentence
                        else:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sentence
                    
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    
                    # Analyze each chunk
                    scores = []
                    for chunk in chunks[:10]:  # Limit chunks
                        result = sentiment_pipeline(chunk)[0]
                        scores.append(
                            result['score'] if result['label'] == 'POSITIVE' else -result['score']
                        )
                    
                    avg_score = sum(scores) / len(scores) if scores else 0
                    
                    sentiment_result['score'] = (avg_score + 1) / 2  # Normalize to 0-1
                    sentiment_result['positive_score'] = max(0, avg_score)
                    sentiment_result['negative_score'] = max(0, -avg_score)
                    sentiment_result['label'] = 'POSITIVE' if avg_score > 0.1 else ('NEGATIVE' if avg_score < -0.1 else 'NEUTRAL')
                else:
                    result = sentiment_pipeline(text)[0]
                    sentiment_result['score'] = result['score']
                    sentiment_result['label'] = result['label']
                    
            except Exception as e:
                logger.warning(f"Model sentiment analysis failed: {e}")
        
        # Fallback to simple sentiment analysis
        sentiment_result = self._simple_sentiment_analysis(text, sentiment_result)
        
        return sentiment_result
    
    def _simple_sentiment_analysis(self, text: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Simple sentiment analysis using word lists (fallback).
        
        Args:
            text: Input text
            result: Existing result dictionary
        
        Returns:
            Updated result dictionary
        """
        positive_words = {
            'good', 'great', 'excellent', 'positive', 'wonderful', 'amazing',
            'fantastic', 'awesome', 'best', 'happy', 'joy', 'love', 'beautiful',
            'success', 'successful', 'impressive', 'outstanding', 'perfect'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'negative', 'poor', 'horrible',
            'worst', 'sad', 'angry', 'hate', 'ugly', 'failure', 'failed',
            'disappointing', 'disappointing', 'wrong', 'problem', 'issue'
        }
        
        words = text.lower().split()
        pos_count = sum(1 for word in words if word.strip('.,!?') in positive_words)
        neg_count = sum(1 for word in words if word.strip('.,!?') in negative_words)
        
        total = pos_count + neg_count
        if total > 0:
            result['positive_score'] = pos_count / total
            result['negative_score'] = neg_count / total
            result['score'] = (pos_count - neg_count) / total * 0.5 + 0.5
            
            if pos_count > neg_count:
                result['label'] = 'POSITIVE'
                result['overall'] = 'positive'
            elif neg_count > pos_count:
                result['label'] = 'NEGATIVE'
                result['overall'] = 'negative'
            else:
                result['label'] = 'NEUTRAL'
                result['overall'] = 'neutral'
        
        return result
    
    def extract_topics(self, text: str, n_topics: int = 5) -> List[str]:
        """
        Extract main topics from the document.
        
        Args:
            text: Input text
            n_topics: Number of topics to extract
        
        Returns:
            List of topic strings
        """
        if not text:
            return []
        
        # Use keyword extraction as topics
        keywords = self.extract_keywords(text, n_keywords=n_topics * 2)
        
        # Group similar keywords into topics
        topics = []
        used_keywords = set()
        
        for keyword in keywords:
            if keyword in used_keywords:
                continue
            
            # Find similar keywords
            similar = [keyword]
            for other in keywords:
                if other not in used_keywords and self._are_keywords_similar(keyword, other):
                    similar.append(other)
            
            # Create topic from similar keywords
            topic = ' '.join(similar[:3])  # Use up to 3 keywords per topic
            topics.append(topic)
            
            used_keywords.update(similar)
            
            if len(topics) >= n_topics:
                break
        
        return topics
    
    def _are_keywords_similar(self, kw1: str, kw2: str) -> bool:
        """
        Check if two keywords are similar.
        
        Args:
            kw1: First keyword
            kw2: Second keyword
        
        Returns:
            True if similar
        """
        # Simple similarity check
        if kw1 == kw2:
            return True
        
        # Check if one contains the other
        if kw1 in kw2 or kw2 in kw1:
            return True
        
        # Check edit distance (simple version)
        if len(kw1) > 3 and len(kw2) > 3:
            common_chars = sum(1 for c in kw1 if c in kw2)
            similarity = common_chars / max(len(kw1), len(kw2))
            return similarity > 0.6
        
        return False
    
    def generate_insights(self, text: str) -> List[str]:
        """
        Generate insights about the document.
        
        Args:
            text: Input text
        
        Returns:
            List of insight strings
        """
        insights = []
        
        if not text:
            return insights
        
        # Document statistics insights
        word_count = len(text.split())
        sentence_count = len(self._split_sentences(text))
        
        if word_count > 1000:
            insights.append(f"This is a lengthy document with {word_count} words.")
        elif word_count > 500:
            insights.append(f"This is a medium-length document with {word_count} words.")
        else:
            insights.append(f"This is a short document with {word_count} words.")
        
        # Complexity insight
        avg_sentence_length = word_count / max(sentence_count, 1)
        if avg_sentence_length > 25:
            insights.append("The document contains complex, lengthy sentences.")
        elif avg_sentence_length < 10:
            insights.append("The document uses short, concise sentences.")
        
        # Entity insights
        entities = self.extract_entities(text)
        if entities['PERSON']:
            insights.append(f"Mentions {len(entities['PERSON'])} people: {', '.join(entities['PERSON'][:3])}{'...' if len(entities['PERSON']) > 3 else ''}")
        
        if entities['ORG']:
            insights.append(f"References {len(entities['ORG'])} organizations.")
        
        if entities['DATE']:
            insights.append(f"Contains {len(entities['DATE'])} date references.")
        
        if entities['MONEY']:
            total_money = len(entities['MONEY'])
            insights.append(f"Includes {total_money} monetary values.")
        
        # Sentiment insight
        sentiment = self.analyze_sentiment(text)
        if sentiment['label'] != 'NEUTRAL':
            insights.append(f"The overall tone is {sentiment['overall'].lower()}.")
        
        # Keyword insights
        keywords = self.extract_keywords(text, n_keywords=5)
        if keywords:
            insights.append(f"Key topics include: {', '.join(keywords[:3])}")
        
        return insights
    
    def _get_text_statistics(self, text: str) -> Dict[str, Any]:
        """
        Get detailed text statistics.
        
        Args:
            text: Input text
        
        Returns:
            Dictionary containing text statistics
        """
        if not text:
            return {}
        
        words = text.split()
        sentences = self._split_sentences(text)
        paragraphs = text.split('\n\n')
        
        word_lengths = [len(word) for word in words if word]
        sentence_lengths = [len(s.split()) for s in sentences if s]
        
        return {
            'word_count': len(words),
            'sentence_count': len(sentences),
            'paragraph_count': len(paragraphs),
            'character_count': len(text),
            'avg_word_length': np.mean(word_lengths) if word_lengths else 0,
            'avg_sentence_length': np.mean(sentence_lengths) if sentence_lengths else 0,
            'unique_words': len(set(w.lower() for w in words))
        }
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
        
        Returns:
            List of sentences
        """
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _get_word_frequency(self, text: str) -> Dict[str, float]:
        """
        Calculate word frequency in text.
        
        Args:
            text: Input text
        
        Returns:
            Dictionary mapping words to frequencies
        """
        words = text.lower().split()
        stop_words = self._get_stop_words()
        
        # Filter words
        filtered_words = [
            word for word in words
            if len(word) > 2 and word not in stop_words and word.isalpha()
        ]
        
        # Calculate frequency
        word_count = Counter(filtered_words)
        total = len(filtered_words)
        
        return {word: count / total for word, count in word_count.items()}
    
    def _get_stop_words(self) -> set:
        """
        Get set of English stop words.
        
        Returns:
            Set of stop words
        """
        return {
            'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'it', 'this', 'that', 'was', 'were',
            'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'shall', 'can',
            'not', 'no', 'nor', 'so', 'if', 'then', 'than', 'too', 'very',
            'just', 'about', 'above', 'after', 'again', 'all', 'also', 'am',
            'any', 'are', 'as', 'because', 'before', 'below', 'between',
            'both', 'during', 'each', 'few', 'further', 'get', 'got', 'here',
            'her', 'him', 'his', 'how', 'into', 'its', 'me', 'more', 'most',
            'my', 'never', 'now', 'only', 'other', 'our', 'out', 'over', 'own',
            'same', 'she', 'some', 'such', 'take', 'these', 'they', 'those',
            'through', 'under', 'until', 'up', 'we', 'what', 'when',
            'where', 'which', 'while', 'who', 'whom', 'why', 'you', 'your'
        }
    
    def _empty_analysis(self) -> Dict[str, Any]:
        """
        Return empty analysis result.
        
        Returns:
            Empty analysis dictionary
        """
        return {
            'summary': '',
            'bullet_summary': [],
            'keywords': [],
            'entities': {},
            'sentiment': {'overall': 'neutral', 'score': 0.5, 'label': 'NEUTRAL'},
            'topics': [],
            'insights': [],
            'text_stats': {}
        }
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks for processing.
        
        Args:
            text: Input text
            chunk_size: Size of each chunk in words
            overlap: Number of overlapping words between chunks
        
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        words = text.split()
        
        if len(words) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(words):
            end = start + chunk_size
            chunk = ' '.join(words[start:end])
            chunks.append(chunk)
            
            start = end - overlap
            
            if start >= len(words):
                break
        
        return chunks
"""
Question Answering Engine for document-based Q&A.
Provides context-aware answers to user questions about documents.
"""

from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
import logging
import re
import numpy as np
from collections import Counter

logger = logging.getLogger(__name__)


class QuestionAnsweringEngine:
    """
    Document-based Question Answering system.
    
    Features:
    - Context-aware question answering
    - Chat history management
    - Multiple question types support
    - Answer confidence scoring
    """
    
    def __init__(self, 
                 model_name: str = 'deepset/roberta-base-squad2',
                 use_gpu: bool = False):
        """
        Initialize QA Engine.
        
        Args:
            model_name: HuggingFace model name for QA
            use_gpu: Whether to use GPU acceleration
        """
        self.model_name = model_name
        self.use_gpu = use_gpu and self._check_gpu_available()
        
        # QA pipeline cache
        self._qa_pipeline = None
        self._embedder = None
        
        # Chat history
        self.chat_history = []
        
        # Check dependencies
        self._check_dependencies()
        
        logger.info(f"QuestionAnsweringEngine initialized (GPU: {self.use_gpu})")
    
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
        
        try:
            import transformers
            self.transformers_available = True
        except ImportError:
            logger.warning("Transformers library not available")
    
    def _get_qa_pipeline(self):
        """Get or create QA pipeline."""
        if self._qa_pipeline is None and self.transformers_available:
            try:
                from transformers import pipeline
                
                self._qa_pipeline = pipeline(
                    "question-answering",
                    model=self.model_name,
                    device=0 if self.use_gpu else -1
                )
            except Exception as e:
                logger.error(f"Failed to load QA pipeline: {e}")
        
        return self._qa_pipeline
    
    def _get_embedder(self):
        """Get or create sentence embedder for semantic search."""
        if self._embedder is None and self.transformers_available:
            try:
                from sentence_transformers import SentenceTransformer
                
                self._embedder = SentenceTransformer('all-MiniLM-L6-v2')
                if self.use_gpu:
                    self._embedder = self._embedder.to('cuda')
            except Exception as e:
                logger.error(f"Failed to load embedder: {e}")
        
        return self._embedder
    
    def answer_question(self, 
                       question: str, 
                       context: str, 
                       chat_history: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Answer a question based on document context.
        
        Args:
            question: User's question
            context: Document context
            chat_history: Optional chat history for context
        
        Returns:
            Dictionary containing answer and metadata
        """
        if not question or not context:
            return {
                'answer': "I need both a question and document context to provide an answer.",
                'confidence': 0.0,
                'source': 'none'
            }
        
        # Clean and prepare context
        context = self._prepare_context(context)
        
        # Determine question type
        question_type = self._classify_question(question)
        
        # Try model-based QA first
        answer_result = self._model_based_qa(question, context)
        
        # If model confidence is low, try alternative methods
        if answer_result['confidence'] < 0.5:
            alternative = self._rule_based_qa(question, context, question_type)
            if alternative['confidence'] > answer_result['confidence']:
                answer_result = alternative
        
        # Add to chat history
        self.chat_history.append({
            'question': question,
            'answer': answer_result['answer'],
            'confidence': answer_result['confidence'],
            'question_type': question_type
        })
        
        return answer_result
    
    def _prepare_context(self, context: str) -> str:
        """
        Prepare and clean context for QA.
        
        Args:
            context: Raw context text
        
        Returns:
            Cleaned context
        """
        # Remove excessive whitespace
        context = re.sub(r'\s+', ' ', context)
        
        # Remove special characters but keep basic punctuation
        context = re.sub(r'[^\w\s.,!?;:()\-\'\"]', '', context)
        
        return context.strip()
    
    def _classify_question(self, question: str) -> str:
        """
        Classify question type.
        
        Args:
            question: User question
        
        Returns:
            Question type string
        """
        question_lower = question.lower().strip()
        
        # Question type patterns
        patterns = {
            'summary': [
                r'what is this (document|text|article) about',
                r'summarize',
                r'give me a summary',
                r'what.*main',
                r'what.*topic'
            ],
            'entity': [
                r'who (is|are|mentioned)',
                r'what (person|people|company|organization)',
                r'list.*name',
                r'key people',
                r'important.*person'
            ],
            'date': [
                r'when',
                r'what date',
                r'what year',
                r'what time',
                r'how long'
            ],
            'number': [
                r'how many',
                r'how much',
                r'what number',
                r'what percentage',
                r'what (amount|total|sum)'
            ],
            'location': [
                r'where',
                r'what (place|location|city|country|state)'
            ],
            'definition': [
                r'what is',
                r'what are',
                r'define',
                r'explain'
            ],
            'reason': [
                r'why',
                r'what caused',
                r'what reason'
            ],
            'method': [
                r'how',
                r'what way',
                r'what method'
            ],
            'yesno': [
                r'^(is|are|do|does|did|was|were|has|have|had|can|could|will|would|should|may|might)',
                r'(yes|no) (question|answer)'
            ]
        }
        
        for qtype, type_patterns in patterns.items():
            for pattern in type_patterns:
                if re.search(pattern, question_lower):
                    return qtype
        
        return 'general'
    
    def _model_based_qa(self, question: str, context: str) -> Dict[str, Any]:
        """
        Answer question using transformer model.
        
        Args:
            question: User question
            context: Document context
        
        Returns:
            Answer dictionary
        """
        qa_pipeline = self._get_qa_pipeline()
        
        if qa_pipeline is None:
            return {
                'answer': "QA model not available. Using fallback methods.",
                'confidence': 0.0,
                'source': 'fallback'
            }
        
        try:
            # Truncate context if too long
            max_context_length = 512
            if len(context) > max_context_length * 4:
                # Use most relevant portion
                context = self._get_relevant_context_portion(question, context, max_context_length)
            
            result = qa_pipeline(question=question, context=context)
            
            return {
                'answer': result['answer'],
                'confidence': result['score'],
                'source': 'model'
            }
            
        except Exception as e:
            logger.warning(f"Model QA failed: {e}")
            return {
                'answer': "Failed to process question with model.",
                'confidence': 0.0,
                'source': 'error'
            }
    
    def _get_relevant_context_portion(self, 
                                     question: str, 
                                     context: str, 
                                     max_length: int) -> str:
        """
        Get most relevant portion of context for the question.
        
        Args:
            question: User question
            context: Full document context
            max_length: Maximum context length
        
        Returns:
            Relevant context portion
        """
        # Use semantic similarity if embedder available
        embedder = self._get_embedder()
        
        if embedder:
            try:
                # Split context into chunks
                sentences = self._split_sentences(context)
                
                if len(sentences) <= 5:
                    return context
                
                # Get question embedding
                question_embedding = embedder.encode([question])[0]
                
                # Get sentence embeddings in batches
                batch_size = 32
                sentence_embeddings = []
                
                for i in range(0, len(sentences), batch_size):
                    batch = sentences[i:i+batch_size]
                    batch_embeddings = embedder.encode(batch)
                    sentence_embeddings.extend(batch_embeddings)
                
                # Calculate similarities
                similarities = []
                for i, sent_emb in enumerate(sentence_embeddings):
                    sim = self._cosine_similarity(question_embedding, sent_emb)
                    similarities.append((i, sim))
                
                # Sort by similarity
                similarities.sort(key=lambda x: x[1], reverse=True)
                
                # Select top sentences while maintaining order
                selected_indices = sorted([idx for idx, sim in similarities[:10]])
                selected_sentences = [sentences[i] for i in selected_indices]
                
                # Combine until max_length
                result = ""
                for sent in selected_sentences:
                    if len(result) + len(sent) < max_length * 4:
                        result += " " + sent
                
                return result.strip()
                
            except Exception as e:
                logger.warning(f"Semantic search failed: {e}")
        
        # Fallback: use first portion of context
        return context[:max_length * 4]
    
    def _rule_based_qa(self, 
                      question: str, 
                      context: str, 
                      question_type: str) -> Dict[str, Any]:
        """
        Answer question using rule-based methods.
        
        Args:
            question: User question
            context: Document context
            question_type: Type of question
        
        Returns:
            Answer dictionary
        """
        question_lower = question.lower().strip()
        
        # Handle different question types
        if question_type == 'summary':
            return self._answer_summary_question(question, context)
        
        elif question_type == 'entity':
            return self._answer_entity_question(question, context)
        
        elif question_type == 'date':
            return self._answer_date_question(question, context)
        
        elif question_type == 'number':
            return self._answer_number_question(question, context)
        
        elif question_type == 'location':
            return self._answer_location_question(question, context)
        
        elif question_type == 'yesno':
            return self._answer_yesno_question(question, context)
        
        else:
            # General keyword-based answer extraction
            return self._answer_general_question(question, context)
    
    def _answer_summary_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer summary-type questions."""
        # Extract first few sentences as summary
        sentences = self._split_sentences(context)
        
        if sentences:
            summary_sentences = sentences[:3]
            answer = " ".join(summary_sentences)
            
            return {
                'answer': answer,
                'confidence': 0.6,
                'source': 'rule_summary'
            }
        
        return {'answer': "Unable to generate summary.", 'confidence': 0.0, 'source': 'rule'}
    
    def _answer_entity_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer entity-type questions."""
        # Look for capitalized words (potential names)
        capitalized_words = re.findall(r'\b[A-Z][a-z]+\b', context)
        
        # Count occurrences
        word_counts = Counter(capitalized_words)
        
        # Get most common (excluding common words)
        common_words = {'The', 'This', 'That', 'These', 'Those', 'What', 'How', 'Where', 'When', 'Why'}
        entities = [word for word, count in word_counts.most_common(20) if word not in common_words and count > 1]
        
        if entities:
            answer = f"Key entities mentioned: {', '.join(entities[:10])}"
            return {'answer': answer, 'confidence': 0.5, 'source': 'rule_entity'}
        
        return {'answer': "No specific entities found.", 'confidence': 0.3, 'source': 'rule'}
    
    def _answer_date_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer date-type questions."""
        # Date patterns
        date_patterns = [
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',
            r'\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b',
            r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b'
        ]
        
        dates = []
        for pattern in date_patterns:
            dates.extend(re.findall(pattern, context, re.IGNORECASE))
        
        if dates:
            answer = f"Dates mentioned: {', '.join(set(dates)[:5])}"
            return {'answer': answer, 'confidence': 0.7, 'source': 'rule_date'}
        
        return {'answer': "No dates found in the document.", 'confidence': 0.3, 'source': 'rule'}
    
    def _answer_number_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer number-type questions."""
        # Number patterns
        number_patterns = [
            r'\$[\d,]+(?:\.\d{2})?',  # Money
            r'\b\d+(?:\.\d+)?%',  # Percentages
            r'\b\d+(?:\.\d+)?\s*(?:million|billion|trillion|thousand)\b',  # Large numbers
            r'\b\d+(?:\.\d+)?\b'  # Regular numbers
        ]
        
        numbers = []
        for pattern in number_patterns:
            numbers.extend(re.findall(pattern, context, re.IGNORECASE))
        
        if numbers:
            unique_numbers = list(set(numbers))[:10]
            answer = f"Numbers found: {', '.join(unique_numbers)}"
            return {'answer': answer, 'confidence': 0.6, 'source': 'rule_number'}
        
        return {'answer': "No numbers found in the document.", 'confidence': 0.3, 'source': 'rule'}
    
    def _answer_location_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer location-type questions."""
        # Look for common location indicators
        location_indicators = [
            r'\b(?:in|at|from|to|near|through) ([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
        ]
        
        locations = []
        for pattern in location_indicators:
            locations.extend(re.findall(pattern, context))
        
        if locations:
            unique_locations = list(set(locations))[:10]
            answer = f"Locations mentioned: {', '.join(unique_locations)}"
            return {'answer': answer, 'confidence': 0.5, 'source': 'rule_location'}
        
        return {'answer': "No specific locations found.", 'confidence': 0.3, 'source': 'rule'}
    
    def _answer_yesno_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer yes/no questions."""
        # Convert question to statement for keyword search
        question_lower = question.lower().strip()
        
        # Remove question words
        statement = re.sub(r'^(is|are|do|does|did|was|were|has|have|had|can|could|will|would|should|may|might)\s+', '', question_lower)
        statement = statement.rstrip('?')
        
        # Check for presence of key terms in context
        context_lower = context.lower()
        
        # Simple heuristic: if most keywords are present, answer is likely yes
        keywords = [word for word in statement.split() if len(word) > 2]
        
        if keywords:
            present_count = sum(1 for word in keywords if word in context_lower)
            presence_ratio = present_count / len(keywords)
            
            if presence_ratio > 0.6:
                return {'answer': 'Yes, based on the document content.', 'confidence': presence_ratio, 'source': 'rule_yesno'}
            elif presence_ratio < 0.3:
                return {'answer': 'No, this is not mentioned in the document.', 'confidence': 1 - presence_ratio, 'source': 'rule_yesno'}
            else:
                return {'answer': 'The document does not provide clear information to answer this question.', 'confidence': 0.4, 'source': 'rule_yesno'}
        
        return {'answer': 'Unable to determine answer.', 'confidence': 0.0, 'source': 'rule'}
    
    def _answer_general_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answer general questions using keyword matching."""
        # Extract keywords from question
        question_lower = question.lower().strip()
        question_words = [word for word in question_lower.split() if len(word) > 3]
        
        if not question_words:
            return {'answer': "Unable to understand the question.", 'confidence': 0.0, 'source': 'rule'}
        
        # Find sentences containing most keywords
        sentences = self._split_sentences(context)
        
        best_sentence = None
        best_score = 0
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            score = sum(1 for word in question_words if word in sentence_lower)
            
            if score > best_score:
                best_score = score
                best_sentence = sentence
        
        if best_sentence and best_score > 0:
            return {
                'answer': best_sentence,
                'confidence': best_score / len(question_words),
                'source': 'rule_general'
            }
        
        return {'answer': "Could not find relevant information in the document.", 'confidence': 0.2, 'source': 'rule'}
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        try:
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        except:
            return 0.0
    
    def get_chat_history(self) -> List[Dict[str, Any]]:
        """
        Get chat history.
        
        Returns:
            List of chat message dictionaries
        """
        return self.chat_history
    
    def clear_chat_history(self):
        """Clear chat history."""
        self.chat_history = []
    
    def answer_multiple_questions(self, 
                                 questions: List[str], 
                                 context: str) -> List[Dict[str, Any]]:
        """
        Answer multiple questions about a document.
        
        Args:
            questions: List of questions
            context: Document context
        
        Returns:
            List of answer dictionaries
        """
        answers = []
        
        for question in questions:
            answer = self.answer_question(question, context)
            answers.append({
                'question': question,
                **answer
            })
        
        return answers
    
    def get_suggested_questions(self, context: str) -> List[str]:
        """
        Generate suggested questions about the document.
        
        Args:
            context: Document context
        
        Returns:
            List of suggested question strings
        """
        questions = [
            "What is this document about?",
            "Who are the key people mentioned?",
            "What are the important dates?",
            "What are the main topics discussed?",
            "What are the key findings or conclusions?",
            "What numbers or statistics are mentioned?",
            "What organizations or companies are referenced?",
            "What is the overall tone of the document?"
        ]
        
        return questions
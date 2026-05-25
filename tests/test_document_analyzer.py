"""
Comprehensive test suite for the Multimodal Document Analyzer.
"""

import pytest
import os
import sys
from pathlib import Path
import tempfile
import shutil

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDatabaseManager:
    """Tests for DatabaseManager."""
    
    @pytest.fixture
    def db(self):
        """Create a test database."""
        from database.db import DatabaseManager
        
        # Use in-memory database for testing
        db = DatabaseManager(":memory:")
        yield db
    
    def test_create_user(self, db):
        """Test user creation."""
        result = db.create_user("testuser", "test@example.com", "password123")
        assert result is True
        
        # Test duplicate user
        result = db.create_user("testuser", "other@example.com", "password123")
        assert result is False
    
    def test_authenticate_user(self, db):
        """Test user authentication."""
        db.create_user("testuser", "test@example.com", "password123")
        
        # Valid credentials
        user = db.authenticate_user("testuser", "password123")
        assert user is not None
        assert user['username'] == "testuser"
        
        # Invalid credentials
        user = db.authenticate_user("testuser", "wrongpassword")
        assert user is None
    
    def test_add_document(self, db):
        """Test document addition."""
        db.create_user("testuser", "test@example.com", "password123")
        user = db.authenticate_user("testuser", "password123")
        
        doc_id = db.add_document(
            user_id=user['id'],
            filename="test.pdf",
            file_type="pdf",
            file_path="/tmp/test.pdf",
            file_size=1024
        )
        
        assert doc_id > 0
    
    def test_save_and_get_analysis(self, db):
        """Test saving and retrieving analysis results."""
        db.create_user("testuser", "test@example.com", "password123")
        user = db.authenticate_user("testuser", "password123")
        
        doc_id = db.add_document(
            user_id=user['id'],
            filename="test.pdf",
            file_type="pdf",
            file_path="/tmp/test.pdf",
            file_size=1024
        )
        
        analysis_data = {
            'summary': 'Test summary',
            'keywords': ['test', 'analysis'],
            'entities': {'PERSON': ['John']},
            'sentiment': {'label': 'POSITIVE', 'score': 0.8},
            'topics': ['testing'],
            'insights': ['Test insight'],
            'tables': [],
            'images': []
        }
        
        db.save_analysis_result(doc_id, analysis_data)
        
        result = db.get_analysis_result(doc_id)
        assert result is not None
        assert result['summary'] == 'Test summary'
        assert 'test' in result['keywords']


class TestTextCleaner:
    """Tests for TextCleaner."""
    
    @pytest.fixture
    def cleaner(self):
        """Create a TextCleaner instance."""
        from utils.text_cleaner import TextCleaner
        return TextCleaner()
    
    def test_clean_text(self, cleaner):
        """Test basic text cleaning."""
        text = "  Hello   World!  This is   a test.  "
        cleaned = cleaner.clean_text(text)
        assert cleaned == "Hello World! This is a test."
    
    def test_extract_structured_info(self, cleaner):
        """Test structured information extraction."""
        text = "Contact me at test@example.com or visit https://example.com. Call 555-123-4567."
        info = cleaner.extract_structured_info(text)
        
        assert 'test@example.com' in info['emails']
        assert 'https://example.com' in info['urls']
    
    def test_get_text_statistics(self, cleaner):
        """Test text statistics."""
        text = "Hello world. This is a test. Another sentence here."
        stats = cleaner.get_text_statistics(text)
        
        assert stats['words'] == 9
        assert stats['sentences'] == 3
        assert stats['paragraphs'] == 1
    
    def test_split_into_sentences(self, cleaner):
        """Test sentence splitting."""
        text = "Hello world. This is a test. Another sentence here."
        sentences = cleaner.split_into_sentences(text)
        
        assert len(sentences) == 3
        assert sentences[0] == "Hello world."


class TestDocumentAnalyzer:
    """Tests for DocumentAnalyzer."""
    
    @pytest.fixture
    def analyzer(self):
        """Create a DocumentAnalyzer instance."""
        from models.document_model import DocumentAnalyzer
        return DocumentAnalyzer()
    
    def test_extract_keywords(self, analyzer):
        """Test keyword extraction."""
        text = "Machine learning is a subset of artificial intelligence. Machine learning algorithms learn from data."
        keywords = analyzer.extract_keywords(text, n_keywords=5)
        
        assert len(keywords) > 0
        assert 'machine' in keywords or 'learning' in keywords
    
    def test_generate_bullet_summary(self, analyzer):
        """Test bullet summary generation."""
        text = """
        Artificial intelligence is transforming the world. 
        Machine learning is a key component of AI.
        Deep learning has achieved remarkable results.
        Natural language processing enables computers to understand text.
        Computer vision allows machines to see and interpret images.
        """
        summary = analyzer.generate_bullet_summary(text, n_points=3)
        
        assert len(summary) <= 3
        assert all(isinstance(s, str) for s in summary)
    
    def test_extract_entities(self, analyzer):
        """Test entity extraction."""
        text = "John works at Google in California. He earned $100,000 in 2023."
        entities = analyzer.extract_entities(text)
        
        assert isinstance(entities, dict)
        assert 'PERSON' in entities or 'ORG' in entities or 'LOC' in entities
    
    def test_analyze_sentiment(self, analyzer):
        """Test sentiment analysis."""
        positive_text = "This is excellent! I love this product. It's amazing and wonderful."
        result = analyzer.analyze_sentiment(positive_text)
        
        assert isinstance(result, dict)
        assert 'label' in result
        assert 'score' in result
    
    def test_generate_insights(self, analyzer):
        """Test insights generation."""
        text = "The company reported revenue of $1 million, a 20% increase from last year. CEO John Smith announced the results."
        insights = analyzer.generate_insights(text)
        
        assert isinstance(insights, list)
        assert len(insights) > 0
    
    def test_chunk_text(self, analyzer):
        """Test text chunking."""
        text = "This is sentence one. This is sentence two. " * 50
        chunks = analyzer.chunk_text(text, chunk_size=100, overlap=20)
        
        assert len(chunks) > 1
        assert all(isinstance(c, str) for c in chunks)


class TestQuestionAnsweringEngine:
    """Tests for QuestionAnsweringEngine."""
    
    @pytest.fixture
    def qa_engine(self):
        """Create a QA engine instance."""
        from models.qa_engine import QuestionAnsweringEngine
        return QuestionAnsweringEngine()
    
    def test_classify_question(self, qa_engine):
        """Test question classification."""
        assert qa_engine._classify_question("What is this document about?") == "summary"
        assert qa_engine._classify_question("Who are the key people?") == "entity"
        assert qa_engine._classify_question("When was it published?") == "date"
        assert qa_engine._classify_question("How many employees?") == "number"
    
    def test_answer_date_question(self, qa_engine):
        """Test date question answering."""
        context = "The company was founded on January 15, 2020. The IPO happened in March 2022."
        result = qa_engine._answer_date_question("When was it founded?", context)
        
        assert result['confidence'] > 0
        assert '2020' in result['answer'] or '2022' in result['answer']
    
    def test_answer_number_question(self, qa_engine):
        """Test number question answering."""
        context = "The company has 10,000 employees and revenue of $5 million."
        result = qa_engine._answer_number_question("How many employees?", context)
        
        assert result['confidence'] > 0
    
    def test_get_suggested_questions(self, qa_engine):
        """Test suggested questions generation."""
        questions = qa_engine.get_suggested_questions("Some sample text")
        
        assert isinstance(questions, list)
        assert len(questions) > 0
        assert all(isinstance(q, str) for q in questions)


class TestPDFReader:
    """Tests for PDFReader."""
    
    @pytest.fixture
    def sample_pdf(self, tmp_path):
        """Create a sample PDF file for testing."""
        from reportlab.pdfgen import canvas
        
        pdf_path = tmp_path / "sample.pdf"
        c = canvas.Canvas(str(pdf_path))
        c.drawString(100, 750, "Hello World")
        c.drawString(100, 730, "This is a test PDF.")
        c.save()
        
        return str(pdf_path)
    
    def test_extract_text(self, sample_pdf):
        """Test PDF text extraction."""
        from utils.pdf_reader import PDFReader
        
        reader = PDFReader(sample_pdf)
        text = reader.extract_text()
        
        assert "Hello World" in text or "test PDF" in text
    
    def test_get_page_count(self, sample_pdf):
        """Test PDF page count."""
        from utils.pdf_reader import PDFReader
        
        reader = PDFReader(sample_pdf)
        assert reader.pages_count >= 1
    
    def test_extract_metadata(self, sample_pdf):
        """Test PDF metadata extraction."""
        from utils.pdf_reader import PDFReader
        
        reader = PDFReader(sample_pdf)
        metadata = reader.extract_metadata()
        
        assert isinstance(metadata, dict)
        assert 'file_name' in metadata


class TestTableExtractor:
    """Tests for TableExtractor."""
    
    @pytest.fixture
    def extractor(self):
        """Create a TableExtractor instance."""
        from utils.table_extractor import TableExtractor
        return TableExtractor()
    
    def test_clean_table_data(self, extractor):
        """Test table data cleaning."""
        import pandas as pd
        
        df = pd.DataFrame({
            'A': ['  Hello  ', '  World  ', None],
            'B': [1, 2, None],
            'C': [None, None, None]
        })
        
        cleaned = extractor.clean_table_data(df)
        
        assert cleaned.shape[1] < df.shape[1]  # Empty column removed
        assert cleaned.iloc[0, 0] == 'Hello'


class TestOCREngine:
    """Tests for OCREngine."""
    
    @pytest.fixture
    def ocr_engine(self):
        """Create an OCREngine instance."""
        from utils.ocr_engine import OCREngine
        return OCREngine()
    
    def test_initialization(self, ocr_engine):
        """Test OCREngine initialization."""
        assert hasattr(ocr_engine, 'languages')
        assert isinstance(ocr_engine.languages, list)


class TestImageReader:
    """Tests for ImageReader."""
    
    @pytest.fixture
    def sample_image(self, tmp_path):
        """Create a sample image for testing."""
        from PIL import Image
        
        img = Image.new('RGB', (100, 100), color='red')
        img_path = tmp_path / "sample.jpg"
        img.save(str(img_path))
        
        return str(img_path)
    
    def test_get_metadata(self, sample_image):
        """Test image metadata extraction."""
        from utils.image_reader import ImageReader
        
        reader = ImageReader(sample_image)
        metadata = reader.get_metadata()
        
        assert metadata['format'] == 'JPEG'
        assert metadata['width'] == 100
        assert metadata['height'] == 100
    
    def test_analyze_image_content(self, sample_image):
        """Test image content analysis."""
        from utils.image_reader import ImageReader
        
        reader = ImageReader(sample_image)
        analysis = reader.analyze_image_content()
        
        assert 'size' in analysis
        assert 'format' in analysis


# Integration Tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    @pytest.fixture
    def setup_integration(self, tmp_path):
        """Set up integration test environment."""
        from database.db import DatabaseManager
        from models.document_model import DocumentAnalyzer
        
        # Create test database
        db = DatabaseManager(str(tmp_path / "test.db"))
        
        # Create test user
        db.create_user("integration_test", "test@example.com", "password123")
        user = db.authenticate_user("integration_test", "password123")
        
        # Create analyzer
        analyzer = DocumentAnalyzer()
        
        return {
            'db': db,
            'user': user,
            'analyzer': analyzer,
            'tmp_path': tmp_path
        }
    
    def test_full_document_workflow(self, setup_integration):
        """Test complete document analysis workflow."""
        db = setup_integration['db']
        user = setup_integration['user']
        analyzer = setup_integration['analyzer']
        
        # Simulate document text
        document_text = """
        Artificial Intelligence (AI) is transforming industries worldwide.
        Machine learning, a subset of AI, enables computers to learn from data.
        Companies like Google, Microsoft, and Amazon are investing heavily in AI research.
        The global AI market is expected to reach $500 billion by 2025.
        """
        
        # Analyze document
        analysis = analyzer.analyze_document(document_text)
        
        # Verify analysis results
        assert 'summary' in analysis
        assert 'keywords' in analysis
        assert 'entities' in analysis
        assert 'sentiment' in analysis
        
        # Save to database
        doc_id = db.add_document(
            user_id=user['id'],
            filename="ai_report.txt",
            file_type="txt",
            file_path="/tmp/ai_report.txt",
            file_size=len(document_text)
        )
        
        db.save_analysis_result(doc_id, analysis)
        
        # Retrieve and verify
        saved_analysis = db.get_analysis_result(doc_id)
        assert saved_analysis is not None
        assert saved_analysis['summary'] == analysis['summary']


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
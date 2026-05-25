# 📄 AI-Powered Multimodal Document Analyzer

A production-ready Streamlit application that uses AI to analyze documents containing text, images, tables, charts, and scanned content. Extract insights, answer questions, and generate comprehensive reports.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)

## ✨ Features

### 📥 Document Input
- **Multi-format support**: PDF, DOCX, JPG, PNG, TXT
- **Drag & drop** interface
- **Batch upload** capability
- **Scanned document** support

### 🔍 Document Understanding
- **Text extraction** from native and scanned documents
- **Table extraction** with pandas DataFrame conversion
- **Image analysis** with computer vision
- **Metadata extraction** (authors, dates, keywords)
- **Document structure** detection (headings, sections)

### 🤖 AI Analysis
- **Summarization**: Executive summaries and bullet points
- **Named Entity Recognition**: People, organizations, locations, dates
- **Sentiment Analysis**: Overall tone and confidence scores
- **Keyword Extraction**: Key topics and themes
- **Topic Modeling**: Main subjects and themes
- **Insights Generation**: Automated document insights

### 💬 Smart Q&A
- **Context-aware** question answering
- **Chat interface** with conversation history
- **Multiple question types**: Who, what, when, where, how many
- **Confidence scoring** for answers
- **Suggested questions** for exploration

### 👤 User Features
- **User authentication** (login/register)
- **Document history** and management
- **Search functionality** across documents
- **Saved reports** for future reference
- **Dark mode** support

## 🏗️ Architecture

```
┌─────────────────┐
│   Streamlit UI  │
└────────┬────────┘
         │
┌────────▼────────┐
│ Document Layer  │  ← PDF, Image, DOCX Readers
└────────┬────────┘
         │
┌────────▼────────┐
│   OCR Engine    │  ← Tesseract, EasyOCR
└────────┬────────┘
         │
┌────────▼────────┐
│  Table Extract  │  ← Camelot, pdfplumber
└────────┬────────┘
         │
┌────────▼────────┐
│  Text Cleaner   │  ← Preprocessing & Normalization
└────────┬────────┘
         │
┌────────▼────────┐
│   AI Engine     │  ← Transformers, BERT, T5
└────────┬────────┘
         │
┌────────▼────────┐
│  QA System      │  ← Question Answering
└────────┬────────┘
         │
┌────────▼────────┐
│   Database      │  ← SQLite
└─────────────────┘
```

## 📁 Project Structure

```
multimodal-document-analyzer/
├── app.py                      # Main Streamlit application
├── database/
│   └── db.py                   # Database management & authentication
├── utils/
│   ├── __init__.py
│   ├── pdf_reader.py           # PDF processing
│   ├── image_reader.py         # Image processing
│   ├── ocr_engine.py           # OCR capabilities
│   ├── table_extractor.py      # Table extraction
│   ├── text_cleaner.py         # Text preprocessing
│   └── doc_reader.py           # DOCX/TXT processing
├── models/
│   ├── __init__.py
│   ├── document_model.py       # AI analysis engine
│   └── qa_engine.py            # Question answering
├── tests/
│   ├── __init__.py
│   └── test_document_analyzer.py  # Comprehensive tests
├── uploads/                    # Uploaded documents (created on first run)
├── reports/                    # Generated reports (created on first run)
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container configuration
├── docker-compose.yml          # Docker Compose setup
└── README.md                   # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- Tesseract OCR (for scanned documents)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/multimodal-document-analyzer.git
cd multimodal-document-analyzer
```

2. **Install system dependencies** (Ubuntu/Debian)
```bash
# Install Tesseract OCR
sudo apt-get update
sudo apt-get install -y tesseract-ocr

# Install poppler for PDF processing
sudo apt-get install -y poppler-utils
```

3. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

4. **Install Python dependencies**
```bash
pip install -r requirements.txt
```

5. **Download spaCy model** (optional, for enhanced NLP)
```bash
python -m spacy download en_core_web_sm
```

6. **Run the application**
```bash
streamlit run app.py
```

7. **Access the application**
Open your browser and navigate to: `http://localhost:8501`

## 🐳 Docker Deployment

### Build and run with Docker

```bash
# Build the Docker image
docker build -t ai-document-analyzer .

# Run the container
docker run -d -p 8501:8501 \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/reports:/app/reports \
  -v $(pwd)/database:/app/database \
  ai-document-analyzer
```

### Using Docker Compose (Recommended)

```bash
# Start the application
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the application
docker-compose down
```

Access the application at `http://localhost:8501`

## 📊 Usage Guide

### 1. User Registration & Login
- Create an account on the login page
- Use your credentials to access the application

### 2. Upload Documents
- Navigate to "Upload Document" in the sidebar
- Drag and drop files or click to browse
- Supported formats: PDF, DOCX, JPG, PNG, TXT

### 3. View Analysis Results
- After upload, analysis runs automatically
- View comprehensive analysis including:
  - Executive summary
  - Key points and bullet summary
  - Named entities (people, organizations, dates)
  - Sentiment analysis with visualization
  - Extracted tables
  - Document insights

### 4. Chat with Document
- Select a document from "My Documents"
- Use the chat interface to ask questions
- Try suggested questions or ask your own
- The AI will answer based on document content

### 5. Export Reports
- Generate PDF or TXT reports
- Reports include full analysis results
- Download and share with others

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Application
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Database
DATABASE_PATH=database/document_analyzer.db

# AI Models (optional)
USE_GPU=false
MAX_DOCUMENT_LENGTH=10000

# OCR
TESSERACT_CMD=tesseract
OCR_LANGUAGES=eng
```

### Custom Model Configuration

Edit `models/document_model.py` to use different HuggingFace models:

```python
# Change summarization model
summarizer = pipeline(
    "summarization",
    model="your-custom-model-name",  # Change this
    device=0 if use_gpu else -1
)
```

## 🧪 Testing

Run the test suite:

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

## 📈 Performance Considerations

- **Large documents**: Documents over 10,000 words are automatically chunked
- **Memory usage**: Consider using GPU for large-scale processing
- **Concurrent users**: For production, use a proper WSGI server
- **Database**: SQLite is suitable for single-user; consider PostgreSQL for multi-user

## 🔒 Security

- **Password hashing**: Uses PBKDF2 with random salt
- **Input validation**: All file uploads are validated
- **SQL injection protection**: Uses parameterized queries
- **File type validation**: Only allowed file types are processed

## 🛠️ Troubleshooting

### Common Issues

1. **Tesseract not found**
```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract

# Windows
# Download from: https://github.com/UB-Mannheim/tesseract/wiki
```

2. **PDF extraction fails**
```bash
# Install poppler-utils
sudo apt-get install poppler-utils
```

3. **Model download fails**
```bash
# Set HF_HOME environment variable
export HF_HOME=/path/to/cache
```

4. **Memory errors**
- Reduce document size or increase system memory
- Use GPU acceleration if available
- Process documents in smaller batches

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Streamlit** for the amazing web framework
- **Hugging Face** for transformer models
- **Tesseract** for OCR capabilities
- **spaCy** for NLP utilities
- **pdfplumber** for PDF processing

## 📧 Support

For issues and questions:
- GitHub Issues: [Create an issue](https://github.com/yourusername/multimodal-document-analyzer/issues)
- Email: your.email@example.com

## 🗺️ Roadmap

- [ ] Multi-language support
- [ ] Advanced chart analysis
- [ ] Handwriting recognition improvements
- [ ] Real-time collaboration
- [ ] API endpoints for integration
- [ ] Advanced analytics dashboard
- [ ] Mobile-responsive design
- [ ] Cloud storage integration (S3, Google Drive)
- [ ] Advanced search with filters
- [ ] Document comparison features

---

**Built with ❤️ using Streamlit and Python**

*If you find this project helpful, please give it a ⭐ on GitHub!*#   m u l t i - m o d e l - a n a l y s i z e r  
 
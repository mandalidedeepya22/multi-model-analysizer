"""
AI-Powered Multimodal Document Analyzer
Main Streamlit Application
"""

import streamlit as st
import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import plotly.express as px
from typing import Dict, List, Any, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import custom modules
from database.db import DatabaseManager
from utils.pdf_reader import PDFReader
from utils.image_reader import ImageReader
from utils.ocr_engine import OCREngine
from utils.table_extractor import TableExtractor
from utils.text_cleaner import TextCleaner
from utils.doc_reader import DocReader
from models.document_model import DocumentAnalyzer
from models.qa_engine import QuestionAnsweringEngine

# Page configuration
st.set_page_config(
    page_title="AI Document Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stExpander {
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #E3F2FD;
        margin-left: 20%;
    }
    .bot-message {
        background-color: #F5F5F5;
        margin-right: 20%;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .high-confidence {
        background-color: #4CAF50;
        color: white;
    }
    .medium-confidence {
        background-color: #FF9800;
        color: white;
    }
    .low-confidence {
        background-color: #F44336;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


class DocumentAnalyzerApp:
    """Main application class for the Document Analyzer."""
    
    def __init__(self):
        """Initialize the application."""
        self.db = DatabaseManager()
        self.current_user = None
        self.current_document = None
        self.current_analysis = None
        self.document_text = ""
        self.qa_engine = None
        
        # Initialize session state
        self._init_session_state()
    
    def _init_session_state(self):
        """Initialize Streamlit session state."""
        if 'logged_in' not in st.session_state:
            st.session_state.logged_in = False
        if 'user' not in st.session_state:
            st.session_state.user = None
        if 'document_id' not in st.session_state:
            st.session_state.document_id = None
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'analysis_complete' not in st.session_state:
            st.session_state.analysis_complete = False
        if 'dark_mode' not in st.session_state:
            st.session_state.dark_mode = False
    
    def run(self):
        """Run the main application."""
        self._init_session_state()
        
        # Sidebar
        with st.sidebar:
            self._render_sidebar()
        
        # Main content
        if st.session_state.logged_in:
            self._render_main_content()
        else:
            self._render_login_page()
    
    def _render_sidebar(self):
        """Render sidebar navigation."""
        st.title("📄 Document Analyzer")
        
        # User info
        if st.session_state.logged_in:
            st.write(f"Welcome, **{st.session_state.user['username']}**")
            st.divider()
        
        # Navigation
        page = st.radio(
            "Navigation",
            ["🏠 Home", "📤 Upload Document", "📊 Analysis Results", "💬 Chat", "📁 My Documents", "⚙️ Settings"],
            label_visibility="collapsed"
        )
        
        st.session_state.current_page = page
        
        st.divider()
        
        # Quick stats
        if st.session_state.logged_in:
            user_docs = self.db.get_user_documents(st.session_state.user['id'])
            st.metric("Documents Analyzed", len(user_docs))
            
            if user_docs:
                processed = sum(1 for doc in user_docs if doc['is_processed'])
                st.metric("Successfully Processed", processed)
        
        st.divider()
        
        # Logout button
        if st.session_state.logged_in:
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state.logged_in = False
                st.session_state.user = None
                st.session_state.document_id = None
                st.session_state.chat_history = []
                st.rerun()
    
    def _render_login_page(self):
        """Render login/registration page."""
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown('<p class="main-header">📄 AI Document Analyzer</p>', unsafe_allow_html=True)
            st.markdown('<p class="sub-header">Extract insights from your documents using AI</p>', unsafe_allow_html=True)
            
            tab1, tab2 = st.tabs(["Login", "Register"])
            
            with tab1:
                st.subheader("Login to your account")
                username = st.text_input("Username", key="login_username")
                password = st.text_input("Password", type="password", key="login_password")
                
                if st.button("Login", use_container_width=True, type="primary"):
                    user = self.db.authenticate_user(username, password)
                    if user:
                        st.session_state.logged_in = True
                        st.session_state.user = user
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password")
            
            with tab2:
                st.subheader("Create a new account")
                new_username = st.text_input("Username", key="reg_username")
                email = st.text_input("Email", key="reg_email")
                new_password = st.text_input("Password", type="password", key="reg_password")
                confirm_password = st.text_input("Confirm Password", type="password", key="reg_confirm")
                
                if st.button("Register", use_container_width=True, type="primary"):
                    if new_password != confirm_password:
                        st.error("Passwords do not match")
                    elif len(new_password) < 6:
                        st.error("Password must be at least 6 characters")
                    else:
                        if self.db.create_user(new_username, email, new_password):
                            st.success("Account created successfully! Please login.")
                        else:
                            st.error("Username or email already exists")
        
        # Features preview
        with col2:
            st.divider()
            st.markdown("### ✨ Features")
            st.markdown("""
            - 📄 **Multi-format Support**: PDF, DOCX, Images, TXT
            - 🔍 **OCR Capabilities**: Extract text from scanned documents
            - 📊 **Table Extraction**: Automatically detect and extract tables
            - 🤖 **AI Analysis**: Summarization, NER, Sentiment Analysis
            - 💬 **Smart Q&A**: Ask questions about your documents
            - 📑 **Report Generation**: Export analysis results
            """)
    
    def _render_main_content(self):
        """Render main application content based on current page."""
        page = st.session_state.get('current_page', '🏠 Home')
        
        if page == "🏠 Home":
            self._render_home_page()
        elif page == "📤 Upload Document":
            self._render_upload_page()
        elif page == "📊 Analysis Results":
            self._render_analysis_page()
        elif page == "💬 Chat":
            self._render_chat_page()
        elif page == "📁 My Documents":
            self._render_documents_page()
        elif page == "⚙️ Settings":
            self._render_settings_page()
    
    def _render_home_page(self):
        """Render home page."""
        st.markdown('<p class="main-header">📄 AI-Powered Document Analyzer</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Extract insights from documents using advanced AI</p>', unsafe_allow_html=True)
        
        # Quick actions
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("📤 Upload Document", use_container_width=True):
                st.session_state.current_page = "📤 Upload Document"
                st.rerun()
        
        with col2:
            if st.button("📊 View Analysis", use_container_width=True):
                st.session_state.current_page = "📊 Analysis Results"
                st.rerun()
        
        with col3:
            if st.button("💬 Start Chat", use_container_width=True):
                st.session_state.current_page = "💬 Chat"
                st.rerun()
        
        with col4:
            if st.button("📁 My Documents", use_container_width=True):
                st.session_state.current_page = "📁 My Documents"
                st.rerun()
        
        st.divider()
        
        # Recent documents
        st.subheader("📋 Recent Documents")
        user_docs = self.db.get_user_documents(st.session_state.user['id'])[:5]
        
        if user_docs:
            for doc in user_docs:
                with st.expander(f"📄 {doc['filename']} ({doc['file_type']})"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Uploaded:** {doc['upload_timestamp']}")
                        st.write(f"**Status:** {'✅ Processed' if doc['is_processed'] else '⏳ Pending'}")
                    with col2:
                        if doc.get('summary'):
                            st.write(f"**Summary:** {doc['summary'][:200]}...")
                        if doc['is_processed']:
                            if st.button("View Analysis", key=f"view_{doc['id']}"):
                                st.session_state.document_id = doc['id']
                                st.session_state.current_page = "📊 Analysis Results"
                                st.rerun()
        else:
            st.info("No documents yet. Upload your first document to get started!")
        
        # Statistics
        st.divider()
        st.subheader("📈 Your Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        total_docs = len(user_docs)
        processed_docs = sum(1 for doc in user_docs if doc['is_processed'])
        
        with col1:
            st.metric("Total Documents", total_docs)
        
        with col2:
            st.metric("Processed", processed_docs)
        
        with col3:
            if user_docs:
                recent = user_docs[0].get('upload_timestamp', 'N/A')
                st.metric("Last Upload", str(recent)[:10])
    
    def _render_upload_page(self):
        """Render document upload page."""
        st.markdown('<p class="main-header">📤 Upload Document</p>', unsafe_allow_html=True)
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload documents (PDF, DOCX, JPG, PNG, TXT)",
            type=['pdf', 'docx', 'jpg', 'jpeg', 'png', 'txt'],
            accept_multiple_files=True,
            help="Drag and drop files here or click to browse"
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                self._process_uploaded_file(uploaded_file)
    
    def _process_uploaded_file(self, uploaded_file):
        """Process an uploaded file."""
        try:
            # Save uploaded file
            upload_dir = Path("uploads")
            upload_dir.mkdir(exist_ok=True)
            
            file_path = upload_dir / uploaded_file.name
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.getvalue())
            
            # Determine file type
            file_ext = Path(uploaded_file.name).suffix.lower().lstrip('.')
            file_type_map = {
                'pdf': 'pdf',
                'docx': 'docx',
                'txt': 'txt',
                'jpg': 'image',
                'jpeg': 'image',
                'png': 'image'
            }
            file_type = file_type_map.get(file_ext, 'unknown')
            
            # Add to database
            document_id = self.db.add_document(
                user_id=st.session_state.user['id'],
                filename=uploaded_file.name,
                file_type=file_type,
                file_path=str(file_path),
                file_size=uploaded_file.size
            )
            
            if document_id > 0:
                st.success(f"✅ Uploaded: {uploaded_file.name}")
                
                # Process document
                with st.spinner(f"🔄 Processing {uploaded_file.name}..."):
                    self._analyze_document(file_path, file_type, document_id)
                
                st.session_state.document_id = document_id
                st.session_state.analysis_complete = True
                st.session_state.current_page = "📊 Analysis Results"
                st.rerun()
            else:
                st.error(f"Failed to save: {uploaded_file.name}")
        
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
    
    def _analyze_document(self, file_path: str, file_type: str, document_id: int):
        """Analyze a document and save results."""
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            text = ""
            tables = []
            images_data = []
            
            # Extract text based on file type
            status_text.text("📖 Extracting text...")
            progress_bar.progress(20)
            
            if file_type == 'pdf':
                reader = PDFReader(file_path)
                text = reader.extract_text()
                
                # Check if PDF is scanned
                if not text.strip() or reader.is_scanned():
                    status_text.text("🔍 Performing OCR on scanned PDF...")
                    progress_bar.progress(30)
                    ocr = OCREngine()
                    ocr_results = ocr.extract_from_pdf(file_path)
                    text = "\n\n".join(ocr_results.values())
                
                # Extract tables
                status_text.text("📊 Extracting tables...")
                progress_bar.progress(40)
                table_extractor = TableExtractor()
                tables = table_extractor.extract_tables_from_pdf(file_path)
                
            elif file_type == 'docx':
                reader = DocReader(file_path)
                text = reader.extract_text()
                
            elif file_type == 'image':
                status_text.text("🔍 Performing OCR on image...")
                progress_bar.progress(30)
                ocr = OCREngine()
                text = ocr.extract_text(file_path)
                
                # Analyze image
                image_reader = ImageReader(file_path)
                images_data = [image_reader.analyze_image_content()]
                
            elif file_type == 'txt':
                reader = DocReader(file_path)
                text = reader.extract_text()
            
            # Clean text
            status_text.text("🧹 Cleaning text...")
            progress_bar.progress(50)
            cleaner = TextCleaner()
            text = cleaner.clean_for_nlp(text)
            self.document_text = text
            
            # AI Analysis
            status_text.text("🤖 Analyzing document with AI...")
            progress_bar.progress(60)
            
            analyzer = DocumentAnalyzer()
            analysis = analyzer.analyze_document(text)
            
            # Add tables and images info
            analysis['tables'] = []
            for table in tables:
                df = table.get('dataframe')
                if df is not None:
                    analysis['tables'].append({
                        'page': table.get('page'),
                        'rows': len(df),
                        'columns': len(df.columns),
                        'data': df.to_dict('records')
                    })
            
            analysis['images'] = images_data
            
            # Save analysis
            status_text.text("💾 Saving analysis results...")
            progress_bar.progress(80)
            
            self.db.save_analysis_result(document_id, analysis)
            
            # Store current analysis
            self.current_analysis = analysis
            
            progress_bar.progress(100)
            status_text.text("✅ Analysis complete!")
            
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
            progress_bar.empty()
            status_text.empty()
    
    def _render_analysis_page(self):
        """Render analysis results page."""
        if not st.session_state.document_id:
            st.warning("No document selected. Please upload or select a document first.")
            st.session_state.current_page = "📤 Upload Document"
            st.rerun()
            return
        
        # Get analysis results
        analysis = self.db.get_analysis_result(st.session_state.document_id)
        
        if not analysis:
            st.warning("Analysis not found. Please re-analyze the document.")
            st.session_state.current_page = "📤 Upload Document"
            st.rerun()
            return
        
        st.markdown('<p class="main-header">📊 Document Analysis Results</p>', unsafe_allow_html=True)
        
        # Document info
        doc_id = st.session_state.document_id
        user_docs = self.db.get_user_documents(st.session_state.user['id'])
        current_doc = next((d for d in user_docs if d['id'] == doc_id), None)
        
        if current_doc:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Document", current_doc['filename'])
            with col2:
                st.metric("Type", current_doc['file_type'].upper())
            with col3:
                st.metric("Upload Date", str(current_doc['upload_timestamp'])[:10])
        
        st.divider()
        
        # Summary
        with st.expander("📝 Summary", expanded=True):
            st.markdown("### Executive Summary")
            st.write(analysis.get('summary', 'No summary available'))
            
            st.markdown("### Key Points")
            bullet_summary = analysis.get('bullet_summary', [])
            for point in bullet_summary:
                st.markdown(f"• {point}")
        
        # Keywords and Topics
        with st.expander("🏷️ Keywords & Topics", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Keywords")
                keywords = analysis.get('keywords', [])
                for kw in keywords:
                    st.markdown(f"🔑 {kw}")
            
            with col2:
                st.markdown("### Topics")
                topics = analysis.get('topics', [])
                for topic in topics:
                    st.markdown(f"📌 {topic}")
        
        # Entities
        with st.expander("👥 Named Entities", expanded=False):
            entities = analysis.get('entities', {})
            
            col1, col2 = st.columns(2)
            
            with col1:
                if entities.get('PERSON'):
                    st.markdown("### People")
                    for person in entities['PERSON'][:10]:
                        st.markdown(f"👤 {person}")
                
                if entities.get('ORG'):
                    st.markdown("### Organizations")
                    for org in entities['ORG'][:10]:
                        st.markdown(f"🏢 {org}")
                
                if entities.get('LOC'):
                    st.markdown("### Locations")
                    for loc in entities['LOC'][:10]:
                        st.markdown(f"📍 {loc}")
            
            with col2:
                if entities.get('DATE'):
                    st.markdown("### Dates")
                    for date in entities['DATE'][:10]:
                        st.markdown(f"📅 {date}")
                
                if entities.get('MONEY'):
                    st.markdown("### Monetary Values")
                    for money in entities['MONEY'][:10]:
                        st.markdown(f"💰 {money}")
                
                if entities.get('PERCENT'):
                    st.markdown("### Percentages")
                    for pct in entities['PERCENT'][:10]:
                        st.markdown(f"📊 {pct}")
        
        # Sentiment
        with st.expander("😊 Sentiment Analysis", expanded=False):
            sentiment = analysis.get('sentiment', {})
            
            col1, col2 = st.columns(2)
            
            with col1:
                sentiment_label = sentiment.get('label', 'NEUTRAL')
                sentiment_score = sentiment.get('score', 0.5)
                
                if sentiment_label == 'POSITIVE':
                    st.success(f"Sentiment: {sentiment_label}")
                elif sentiment_label == 'NEGATIVE':
                    st.error(f"Sentiment: {sentiment_label}")
                else:
                    st.info(f"Sentiment: {sentiment_label}")
                
                st.metric("Confidence Score", f"{sentiment_score:.2%}")
            
            with col2:
                # Sentiment visualization
                sentiment_data = {
                    'Type': ['Positive', 'Negative'],
                    'Score': [
                        sentiment.get('positive_score', 0.5),
                        sentiment.get('negative_score', 0.5)
                    ]
                }
                df = pd.DataFrame(sentiment_data)
                fig = px.bar(df, x='Type', y='Score', color='Type', 
                            color_discrete_map={'Positive': 'green', 'Negative': 'red'},
                            range_y=[0, 1])
                st.plotly_chart(fig, use_container_width=True)
        
        # Tables
        tables = analysis.get('tables', [])
        if tables:
            with st.expander(f"📊 Tables ({len(tables)} found)", expanded=False):
                for i, table in enumerate(tables):
                    st.markdown(f"#### Table {i+1} (Page {table.get('page', 'N/A')})")
                    if table.get('data'):
                        df = pd.DataFrame(table['data'])
                        st.dataframe(df, use_container_width=True)
        
        # Insights
        with st.expander("💡 Insights", expanded=False):
            insights = analysis.get('insights', [])
            for insight in insights:
                st.markdown(f"💡 {insight}")
        
        # Text Statistics
        with st.expander("📈 Text Statistics", expanded=False):
            stats = analysis.get('text_stats', {})
            if stats:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Words", stats.get('word_count', 0))
                with col2:
                    st.metric("Sentences", stats.get('sentence_count', 0))
                with col3:
                    st.metric("Paragraphs", stats.get('paragraph_count', 0))
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Avg Word Length", f"{stats.get('avg_word_length', 0):.1f}")
                with col2:
                    st.metric("Avg Sentence Length", f"{stats.get('avg_sentence_length', 0):.1f}")
        
        # Download report
        st.divider()
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📥 Download PDF Report", use_container_width=True):
                self._generate_pdf_report(analysis, current_doc)
        
        with col2:
            if st.button("📥 Download TXT Report", use_container_width=True):
                self._generate_txt_report(analysis, current_doc)
        
        with col3:
            if st.button("💬 Start Chat", use_container_width=True):
                st.session_state.current_page = "💬 Chat"
                st.rerun()
    
    def _render_chat_page(self):
        """Render chat with document page."""
        st.markdown('<p class="main-header">💬 Chat with Document</p>', unsafe_allow_html=True)
        
        if not st.session_state.document_id:
            st.warning("No document selected. Please select a document first.")
            st.session_state.current_page = "📁 My Documents"
            st.rerun()
            return
        
        # Get document text for context
        if not self.document_text:
            # Try to get from database
            analysis = self.db.get_analysis_result(st.session_state.document_id)
            if analysis:
                self.document_text = analysis.get('full_analysis', {}).get('original_text', '')
        
        # Initialize QA engine
        if self.qa_engine is None:
            self.qa_engine = QuestionAnsweringEngine()
        
        # Chat interface
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Chat messages
            chat_container = st.container()
            with chat_container:
                for message in st.session_state.chat_history:
                    # User message
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>You:</strong> {message['question']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Bot message
                    confidence_class = 'high-confidence'
                    if message.get('confidence', 1) < 0.5:
                        confidence_class = 'low-confidence'
                    elif message.get('confidence', 1) < 0.8:
                        confidence_class = 'medium-confidence'
                    
                    st.markdown(f"""
                    <div class="chat-message bot-message">
                        <strong>Assistant:</strong> {message['answer']}
                        <br>
                        <span class="confidence-badge {confidence_class}">
                            Confidence: {message.get('confidence', 0):.0%}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
        
        with col2:
            # Suggested questions
            st.markdown("### 💡 Suggested Questions")
            suggested = self.qa_engine.get_suggested_questions(self.document_text)
            for q in suggested[:5]:
                if st.button(q, key=f"sugg_{q[:20]}", use_container_width=True):
                    st.session_state.user_question = q
        
        # Input
        st.divider()
        question = st.text_input(
            "Ask a question about the document:",
            key="user_question",
            placeholder="e.g., What is this document about?"
        )
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Ask", use_container_width=True, type="primary"):
                if question:
                    with st.spinner("Thinking..."):
                        answer = self.qa_engine.answer_question(question, self.document_text)
                        
                        st.session_state.chat_history.append({
                            'question': question,
                            'answer': answer['answer'],
                            'confidence': answer['confidence']
                        })
                        
                        # Save to database
                        self.db.add_chat_message(
                            st.session_state.document_id,
                            question,
                            answer['answer']
                        )
                    
                    st.rerun()
        
        # Clear chat
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            self.qa_engine.clear_chat_history()
            st.rerun()
    
    def _render_documents_page(self):
        """Render user documents page."""
        st.markdown('<p class="main-header">📁 My Documents</p>', unsafe_allow_html=True)
        
        # Search
        search_query = st.text_input("🔍 Search documents...", placeholder="Search by filename or content")
        
        # Get documents
        if search_query:
            documents = self.db.search_documents(st.session_state.user['id'], search_query)
        else:
            documents = self.db.get_user_documents(st.session_state.user['id'])
        
        if documents:
            # Display as table
            df = pd.DataFrame(documents)
            
            st.dataframe(
                df[['filename', 'file_type', 'upload_timestamp', 'is_processed']].rename(
                    columns={
                        'filename': 'Document',
                        'file_type': 'Type',
                        'upload_timestamp': 'Upload Date',
                        'is_processed': 'Status'
                    }
                ),
                use_container_width=True,
                column_config={
                    'Status': st.column_config.TextColumn(
                        'Status',
                        help='Processing status',
                        width='small'
                    )
                }
            )
            
            # Actions
            st.subheader("Actions")
            selected_doc = st.selectbox(
                "Select a document:",
                options=[f"{d['filename']} (ID: {d['id']})" for d in documents],
                key="doc_select"
            )
            
            if selected_doc:
                doc_id = int(selected_doc.split('(ID: ')[1].rstrip(')'))
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if st.button("📊 View Analysis", use_container_width=True):
                        st.session_state.document_id = doc_id
                        st.session_state.current_page = "📊 Analysis Results"
                        st.rerun()
                
                with col2:
                    if st.button("💬 Chat", use_container_width=True):
                        st.session_state.document_id = doc_id
                        st.session_state.current_page = "💬 Chat"
                        st.rerun()
                
                with col3:
                    if st.button("🗑️ Delete", use_container_width=True):
                        st.warning("Delete functionality coming soon!")
        else:
            st.info("No documents found. Upload your first document!")
    
    def _render_settings_page(self):
        """Render settings page."""
        st.markdown('<p class="main-header">⚙️ Settings</p>', unsafe_allow_html=True)
        
        # User profile
        st.subheader("👤 Profile")
        user = st.session_state.user
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.text_input("Username", value=user['username'], disabled=True)
            st.text_input("Email", value=user['email'], disabled=True)
        
        with col2:
            st.text_input("Member Since", value=str(user['created_at'])[:10], disabled=True)
            st.text_input("Last Login", value=str(user.get('last_login', 'N/A'))[:10], disabled=True)
        
        st.divider()
        
        # Appearance
        st.subheader("🎨 Appearance")
        
        dark_mode = st.toggle("Dark Mode", value=st.session_state.dark_mode)
        st.session_state.dark_mode = dark_mode
        
        if dark_mode:
            st.markdown("""
            <style>
                .stApp {
                    background-color: #0E1117;
                    color: #FAFAFA;
                }
            </style>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Account actions
        st.subheader("🔧 Account Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 Export All Data", use_container_width=True):
                st.info("Data export functionality coming soon!")
        
        with col2:
            if st.button("🗑️ Delete Account", use_container_width=True, type="secondary"):
                st.warning("Account deletion functionality coming soon!")
    
    def _generate_pdf_report(self, analysis: Dict, document: Dict):
        """Generate PDF report."""
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib import colors
            from reportlab.lib.units import inch
            
            # Create PDF
            report_dir = Path("reports")
            report_dir.mkdir(exist_ok=True)
            
            filename = f"report_{document['filename'].split('.')[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            pdf_path = report_dir / filename
            
            doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
            styles = getSampleStyleSheet()
            story = []
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#1E88E5'),
                spaceAfter=30
            )
            story.append(Paragraph("AI Document Analysis Report", title_style))
            story.append(Spacer(1, 0.2*inch))
            
            # Document info
            story.append(Paragraph(f"Document: {document['filename']}", styles['Normal']))
            story.append(Paragraph(f"Type: {document['file_type'].upper()}", styles['Normal']))
            story.append(Paragraph(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
            story.append(Spacer(1, 0.3*inch))
            
            # Summary
            story.append(Paragraph("Executive Summary", styles['Heading2']))
            summary = analysis.get('summary', 'No summary available')
            story.append(Paragraph(summary, styles['Normal']))
            story.append(Spacer(1, 0.2*inch))
            
            # Key points
            story.append(Paragraph("Key Points", styles['Heading2']))
            for point in analysis.get('bullet_summary', []):
                story.append(Paragraph(f"• {point}", styles['Normal']))
            story.append(Spacer(1, 0.2*inch))
            
            # Keywords
            story.append(Paragraph("Keywords", styles['Heading2']))
            keywords = analysis.get('keywords', [])
            story.append(Paragraph(", ".join(keywords[:20]), styles['Normal']))
            
            # Build PDF
            doc.build(story)
            
            # Save report to database
            self.db.save_report(
                st.session_state.user['id'],
                st.session_state.document_id,
                'pdf',
                str(pdf_path)
            )
            
            # Download
            with open(pdf_path, 'rb') as f:
                st.download_button(
                    label="📥 Download PDF Report",
                    data=f,
                    file_name=filename,
                    mime='application/pdf'
                )
            
            st.success("PDF report generated successfully!")
        
        except Exception as e:
            st.error(f"Failed to generate PDF: {str(e)}")
    
    def _generate_txt_report(self, analysis: Dict, document: Dict):
        """Generate TXT report."""
        try:
            report_dir = Path("reports")
            report_dir.mkdir(exist_ok=True)
            
            filename = f"report_{document['filename'].split('.')[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            txt_path = report_dir / filename
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("AI DOCUMENT ANALYSIS REPORT\n")
                f.write("=" * 60 + "\n\n")
                
                f.write(f"Document: {document['filename']}\n")
                f.write(f"Type: {document['file_type'].upper()}\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write("-" * 60 + "\n")
                f.write("EXECUTIVE SUMMARY\n")
                f.write("-" * 60 + "\n")
                f.write(analysis.get('summary', 'No summary available') + "\n\n")
                
                f.write("-" * 60 + "\n")
                f.write("KEY POINTS\n")
                f.write("-" * 60 + "\n")
                for point in analysis.get('bullet_summary', []):
                    f.write(f"• {point}\n")
                f.write("\n")
                
                f.write("-" * 60 + "\n")
                f.write("KEYWORDS\n")
                f.write("-" * 60 + "\n")
                f.write(", ".join(analysis.get('keywords', [])) + "\n\n")
                
                f.write("-" * 60 + "\n")
                f.write("NAMED ENTITIES\n")
                f.write("-" * 60 + "\n")
                entities = analysis.get('entities', {})
                for entity_type, values in entities.items():
                    if values:
                        f.write(f"{entity_type}: {', '.join(values[:10])}\n")
                f.write("\n")
                
                f.write("-" * 60 + "\n")
                f.write("SENTIMENT ANALYSIS\n")
                f.write("-" * 60 + "\n")
                sentiment = analysis.get('sentiment', {})
                f.write(f"Overall: {sentiment.get('label', 'NEUTRAL')}\n")
                f.write(f"Score: {sentiment.get('score', 0.5):.2%}\n\n")
                
                f.write("-" * 60 + "\n")
                f.write("INSIGHTS\n")
                f.write("-" * 60 + "\n")
                for insight in analysis.get('insights', []):
                    f.write(f"💡 {insight}\n")
                
                f.write("\n" + "=" * 60 + "\n")
                f.write("End of Report\n")
            
            # Save to database
            self.db.save_report(
                st.session_state.user['id'],
                st.session_state.document_id,
                'txt',
                str(txt_path)
            )
            
            # Download
            with open(txt_path, 'rb') as f:
                st.download_button(
                    label="📥 Download TXT Report",
                    data=f,
                    file_name=filename,
                    mime='text/plain'
                )
            
            st.success("TXT report generated successfully!")
        
        except Exception as e:
            st.error(f"Failed to generate TXT: {str(e)}")


# Run application
if __name__ == "__main__":
    # Create necessary directories
    Path("uploads").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    Path("database").mkdir(exist_ok=True)
    
    app = DocumentAnalyzerApp()
    app.run()
"""
Database module for the Multimodal Document Analyzer.
Handles user authentication, document storage, and analysis history.
"""

import sqlite3
import hashlib
import secrets
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite database operations for the document analyzer."""
    
    def __init__(self, db_path: str = "database/document_analyzer.db"):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._create_tables()
        logger.info(f"Database initialized at {db_path}")
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _create_tables(self):
        """Create all necessary tables if they don't exist."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                is_active BOOLEAN DEFAULT 1
            )
        """)
        
        # Documents table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size INTEGER,
                upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_processed BOOLEAN DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        
        # Analysis results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analysis_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                summary TEXT,
                keywords TEXT,
                entities TEXT,
                sentiment TEXT,
                topics TEXT,
                insights TEXT,
                tables_data TEXT,
                images_data TEXT,
                full_analysis TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)
        
        # Chat history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)
        
        # Saved reports table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS saved_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                document_id INTEGER NOT NULL,
                report_type TEXT NOT NULL,
                report_path TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)
        
        conn.commit()
        conn.close()
        logger.info("Database tables created successfully")
    
    def _hash_password(self, password: str, salt: str = None) -> tuple:
        """
        Hash password with salt.
        
        Args:
            password: Plain text password
            salt: Salt for hashing (generated if None)
            
        Returns:
            Tuple of (hashed_password, salt)
        """
        if salt is None:
            salt = secrets.token_hex(32)
        
        password_hash = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt.encode('utf-8'),
            100000
        )
        
        return password_hash.hex(), salt
    
    def create_user(self, username: str, email: str, password: str) -> bool:
        """
        Create a new user.
        
        Args:
            username: Username
            email: User email
            password: User password
            
        Returns:
            True if user created successfully, False otherwise
        """
        try:
            password_hash, salt = self._hash_password(password)
            
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                "INSERT INTO users (username, email, password_hash, salt) VALUES (?, ?, ?, ?)",
                (username, email, password_hash, salt)
            )
            
            conn.commit()
            conn.close()
            
            logger.info(f"User created: {username}")
            return True
            
        except sqlite3.IntegrityError as e:
            logger.error(f"User creation failed: {e}")
            return False
    
    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """
        Authenticate user.
        
        Args:
            username: Username
            password: User password
            
        Returns:
            User dict if authenticated, None otherwise
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                "SELECT * FROM users WHERE username = ? AND is_active = 1",
                (username,)
            )
            
            user = cursor.fetchone()
            
            if user:
                password_hash, _ = self._hash_password(password, user['salt'])
                
                if password_hash == user['password_hash']:
                    # Update last login
                    cursor.execute(
                        "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?",
                        (user['id'],)
                    )
                    conn.commit()
                    conn.close()
                    
                    logger.info(f"User authenticated: {username}")
                    return dict(user)
            
            conn.close()
            return None
            
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            return None
    
    def add_document(self, user_id: int, filename: str, file_type: str, 
                     file_path: str, file_size: int) -> int:
        """
        Add a new document to the database.
        
        Args:
            user_id: User ID
            filename: Original filename
            file_type: File type (pdf, jpg, png, docx, txt)
            file_path: Path to stored file
            file_size: File size in bytes
            
        Returns:
            Document ID
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                """INSERT INTO documents (user_id, filename, file_type, file_path, file_size) 
                   VALUES (?, ?, ?, ?, ?)""",
                (user_id, filename, file_type, file_path, file_size)
            )
            
            document_id = cursor.lastrowid
            conn.commit()
            conn.close()
            
            logger.info(f"Document added: {filename} (ID: {document_id})")
            return document_id
            
        except Exception as e:
            logger.error(f"Failed to add document: {e}")
            return -1
    
    def save_analysis_result(self, document_id: int, analysis_data: Dict[str, Any]):
        """
        Save analysis results for a document.
        
        Args:
            document_id: Document ID
            analysis_data: Dictionary containing analysis results
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # Convert complex data to JSON strings
            keywords_json = json.dumps(analysis_data.get('keywords', []))
            entities_json = json.dumps(analysis_data.get('entities', {}))
            topics_json = json.dumps(analysis_data.get('topics', []))
            insights_json = json.dumps(analysis_data.get('insights', []))
            tables_json = json.dumps(analysis_data.get('tables', []))
            images_json = json.dumps(analysis_data.get('images', []))
            full_analysis_json = json.dumps(analysis_data)
            
            cursor.execute(
                """INSERT INTO analysis_results 
                   (document_id, summary, keywords, entities, sentiment, topics, 
                    insights, tables_data, images_data, full_analysis)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (document_id, 
                 analysis_data.get('summary', ''),
                 keywords_json,
                 entities_json,
                 analysis_data.get('sentiment', ''),
                 topics_json,
                 insights_json,
                 tables_json,
                 images_json,
                 full_analysis_json)
            )
            
            # Mark document as processed
            cursor.execute(
                "UPDATE documents SET is_processed = 1 WHERE id = ?",
                (document_id,)
            )
            
            conn.commit()
            conn.close()
            
            logger.info(f"Analysis results saved for document {document_id}")
            
        except Exception as e:
            logger.error(f"Failed to save analysis results: {e}")
    
    def get_analysis_result(self, document_id: int) -> Optional[Dict[str, Any]]:
        """
        Get analysis results for a document.
        
        Args:
            document_id: Document ID
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                "SELECT * FROM analysis_results WHERE document_id = ?",
                (document_id,)
            )
            
            result = cursor.fetchone()
            conn.close()
            
            if result:
                # Parse JSON fields
                analysis = {
                    'summary': result['summary'],
                    'keywords': json.loads(result['keywords']),
                    'entities': json.loads(result['entities']),
                    'sentiment': result['sentiment'],
                    'topics': json.loads(result['topics']),
                    'insights': json.loads(result['insights']),
                    'tables': json.loads(result['tables_data']),
                    'images': json.loads(result['images_data']),
                    'full_analysis': json.loads(result['full_analysis'])
                }
                return analysis
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get analysis results: {e}")
            return None
    
    def add_chat_message(self, document_id: int, question: str, answer: str):
        """
        Add a chat message pair to history.
        
        Args:
            document_id: Document ID
            question: User question
            answer: System answer
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                "INSERT INTO chat_history (document_id, question, answer) VALUES (?, ?, ?)",
                (document_id, question, answer)
            )
            
            conn.commit()
            conn.close()
            
            logger.info(f"Chat message added for document {document_id}")
            
        except Exception as e:
            logger.error(f"Failed to add chat message: {e}")
    
    def get_chat_history(self, document_id: int) -> List[Dict[str, Any]]:
        """
        Get chat history for a document.
        
        Args:
            document_id: Document ID
            
        Returns:
            List of chat message dictionaries
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                "SELECT * FROM chat_history WHERE document_id = ? ORDER BY timestamp ASC",
                (document_id,)
            )
            
            messages = []
            for row in cursor.fetchall():
                messages.append({
                    'question': row['question'],
                    'answer': row['answer'],
                    'timestamp': row['timestamp']
                })
            
            conn.close()
            return messages
            
        except Exception as e:
            logger.error(f"Failed to get chat history: {e}")
            return []
    
    def get_user_documents(self, user_id: int) -> List[Dict[str, Any]]:
        """
        Get all documents for a user.
        
        Args:
            user_id: User ID
            
        Returns:
            List of document dictionaries
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                """SELECT d.*, a.summary, a.created_at as analysis_date 
                   FROM documents d
                   LEFT JOIN analysis_results a ON d.id = a.document_id
                   WHERE d.user_id = ?
                   ORDER BY d.upload_timestamp DESC""",
                (user_id,)
            )
            
            documents = []
            for row in cursor.fetchall():
                documents.append({
                    'id': row['id'],
                    'filename': row['filename'],
                    'file_type': row['file_type'],
                    'file_size': row['file_size'],
                    'upload_timestamp': row['upload_timestamp'],
                    'is_processed': row['is_processed'],
                    'summary': row['summary'],
                    'analysis_date': row['analysis_date']
                })
            
            conn.close()
            return documents
            
        except Exception as e:
            logger.error(f"Failed to get user documents: {e}")
            return []
    
    def search_documents(self, user_id: int, query: str) -> List[Dict[str, Any]]:
        """
        Search documents by filename or content.
        
        Args:
            user_id: User ID
            query: Search query
            
        Returns:
            List of matching document dictionaries
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                """SELECT d.*, a.summary 
                   FROM documents d
                   LEFT JOIN analysis_results a ON d.id = a.document_id
                   WHERE d.user_id = ? 
                   AND (d.filename LIKE ? OR a.summary LIKE ?)
                   ORDER BY d.upload_timestamp DESC""",
                (user_id, f'%{query}%', f'%{query}%')
            )
            
            documents = []
            for row in cursor.fetchall():
                documents.append({
                    'id': row['id'],
                    'filename': row['filename'],
                    'file_type': row['file_type'],
                    'upload_timestamp': row['upload_timestamp'],
                    'summary': row['summary']
                })
            
            conn.close()
            return documents
            
        except Exception as e:
            logger.error(f"Failed to search documents: {e}")
            return []
    
    def save_report(self, user_id: int, document_id: int, 
                    report_type: str, report_path: str) -> bool:
        """
        Save a generated report.
        
        Args:
            user_id: User ID
            document_id: Document ID
            report_type: Type of report (pdf, txt)
            report_path: Path to saved report
            
        Returns:
            True if saved successfully
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                "INSERT INTO saved_reports (user_id, document_id, report_type, report_path) VALUES (?, ?, ?, ?)",
                (user_id, document_id, report_type, report_path)
            )
            
            conn.commit()
            conn.close()
            
            logger.info(f"Report saved: {report_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save report: {e}")
            return False
    
    def get_saved_reports(self, user_id: int) -> List[Dict[str, Any]]:
        """
        Get all saved reports for a user.
        
        Args:
            user_id: User ID
            
        Returns:
            List of report dictionaries
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute(
                """SELECT sr.*, d.filename 
                   FROM saved_reports sr
                   JOIN documents d ON sr.document_id = d.id
                   WHERE sr.user_id = ?
                   ORDER BY sr.created_at DESC""",
                (user_id,)
            )
            
            reports = []
            for row in cursor.fetchall():
                reports.append({
                    'id': row['id'],
                    'filename': row['filename'],
                    'report_type': row['report_type'],
                    'report_path': row['report_path'],
                    'created_at': row['created_at']
                })
            
            conn.close()
            return reports
            
        except Exception as e:
            logger.error(f"Failed to get saved reports: {e}")
            return []


# Initialize default database
db_manager = DatabaseManager()
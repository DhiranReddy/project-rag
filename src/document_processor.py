"""
Document processing module for the RAG system.
Handles reading various file formats and chunking text content.
"""

import hashlib
import logging
from pathlib import Path
from typing import Dict, Any

import pypdf
import pandas as pd
from docx import Document
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import UnifiedRAGConfig

# Set up logging
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document reading and chunking"""
    
    def __init__(self, config: UnifiedRAGConfig):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
        )
    
    def read_file(self, file_path: str) -> str:
        """Read file content based on file extension"""
        try:
            file_ext = Path(file_path).suffix.lower()
            
            if file_ext == '.pdf':
                return self._read_pdf(file_path)
            elif file_ext == '.docx':
                return self._read_docx(file_path)
            elif file_ext == '.csv':
                return self._read_csv(file_path)
            elif file_ext in ['.html', '.htm']:
                return self._read_html(file_path)
            else:
                return self._read_text(file_path)
        except Exception as e:
            logger.error(f"Error reading {file_path}: {e}")
            return ""
    
    def _read_text(self, file_path: str) -> str:
        """Read plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
    
    def _read_pdf(self, file_path: str) -> str:
        """Read PDF files"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
        return text
    
    def _read_docx(self, file_path: str) -> str:
        """Read DOCX files"""
        try:
            doc = Document(file_path)
            return '\n'.join([paragraph.text for paragraph in doc.paragraphs])
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {e}")
            return ""
    
    def _read_csv(self, file_path: str) -> str:
        """Read CSV files"""
        try:
            df = pd.read_csv(file_path)
            return df.to_string()
        except Exception as e:
            logger.error(f"Error reading CSV {file_path}: {e}")
            return ""
    
    def _read_html(self, file_path: str) -> str:
        """Read HTML files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                soup = BeautifulSoup(file.read(), 'html.parser')
                return soup.get_text()
        except Exception as e:
            logger.error(f"Error reading HTML {file_path}: {e}")
            return ""
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a document into chunks"""
        content = self.read_file(file_path)
        if not content.strip():
            return {
                "chunks": [], 
                "file_hash": "", 
                "error": "No content found",
                "status": "error",
                "source_file": Path(file_path).name
            }
        
        # Generate file hash
        file_hash = hashlib.md5(content.encode()).hexdigest()
        
        # Split into chunks
        chunks = self.text_splitter.split_text(content)
        
        # Create chunk objects
        chunk_objects = []
        for i, chunk_text in enumerate(chunks):
            chunk_id = f"{Path(file_path).stem}_{i}_{file_hash[:8]}"
            chunk_obj = {
                "chunk_id": chunk_id,
                "text": chunk_text,
                "source_file": Path(file_path).name,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "file_hash": file_hash
            }
            chunk_objects.append(chunk_obj)
        
        return {
            "chunks": chunk_objects,
            "file_hash": file_hash,
            "total_chunks": len(chunks),
            "source_file": Path(file_path).name,
            "status": "success"
        }
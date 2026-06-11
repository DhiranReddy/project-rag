"""
Document processor module.
Reads files in various formats and splits them into chunks.
"""

import hashlib
import logging
from pathlib import Path
from typing import Dict, Any, List

import pypdf
import pandas as pd
from docx import Document
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Reads documents and splits them into chunks."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def read_file(self, file_path: str) -> str:
        """Read file content based on extension."""
        ext = Path(file_path).suffix.lower()
        readers = {
            ".pdf": self._read_pdf,
            ".docx": self._read_docx,
            ".csv": self._read_csv,
            ".html": self._read_html,
            ".htm": self._read_html,
        }
        reader = readers.get(ext, self._read_text)
        try:
            return reader(file_path)
        except Exception as e:
            logger.error("Error reading %s: %s", file_path, e)
            return ""

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a single document into chunks."""
        content = self.read_file(file_path)
        if not content.strip():
            return {"chunks": [], "file_hash": "", "error": "No content", "status": "error", "source_file": Path(file_path).name}

        file_hash = hashlib.md5(content.encode()).hexdigest()
        texts = self.splitter.split_text(content)
        source = Path(file_path).name

        chunks = [
            {
                "chunk_id": f"{Path(file_path).stem}_{i}_{file_hash[:8]}",
                "text": text,
                "source_file": source,
                "chunk_index": i,
                "total_chunks": len(texts),
                "file_hash": file_hash,
            }
            for i, text in enumerate(texts)
        ]

        return {"chunks": chunks, "file_hash": file_hash, "total_chunks": len(texts), "source_file": source, "status": "success"}

    def discover_documents(self, folder: str) -> List[str]:
        """Discover all supported documents in a folder."""
        docs = []
        folder_path = Path(folder)
        if not folder_path.exists():
            logger.warning("Documents folder not found: %s", folder)
            return docs
        for f in folder_path.rglob("*"):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS and not f.name.startswith("."):
                docs.append(str(f))
        return docs

    # --- Private readers ---

    def _read_text(self, path: str) -> str:
        try:
            return Path(path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return Path(path).read_text(encoding="latin-1")

    def _read_pdf(self, path: str) -> str:
        with open(path, "rb") as f:
            return "\n".join(page.extract_text() or "" for page in pypdf.PdfReader(f).pages)

    def _read_docx(self, path: str) -> str:
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)

    def _read_csv(self, path: str) -> str:
        return pd.read_csv(path).to_string()

    def _read_html(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return BeautifulSoup(f.read(), "html.parser").get_text()
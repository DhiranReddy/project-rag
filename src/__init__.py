"""
RAG System - Modular Implementation

A comprehensive Retrieval-Augmented Generation system built with:
- LangGraph workflows for state management
- MongoDB for vector storage  
- Azure OpenAI or Hugging Face for embeddings and chat completion
- Modular architecture for maintainability

Entry point: main.py
"""

from .config import UnifiedRAGConfig
from .document_processor import DocumentProcessor
from .vector_store import VectorStoreManager
from .workflow import UnifiedRAGWorkflow, RAGState
from .system_check import perform_system_check

__version__ = "2.0.0"
__author__ = "RAG System Team"

__all__ = [
    "UnifiedRAGConfig",
    "DocumentProcessor", 
    "VectorStoreManager",
    "UnifiedRAGWorkflow",
    "RAGState",
    "perform_system_check"
]
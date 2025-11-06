"""
Configuration module for the RAG system.
Handles all environment variables and system configuration.
"""

import os
import logging
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables
load_dotenv()

# Set up logging
logger = logging.getLogger(__name__)


class UnifiedRAGConfig:
    """Unified configuration for the RAG system"""
    
    def __init__(self):
        # Azure OpenAI Configuration
        self.azure_openai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
        self.azure_openai_api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
        self.azure_openai_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
        self.embedding_deployment = os.getenv("AZURE_DEPLOYMENT_NAME", "text-embedding-ada-002")
        self.chat_deployment = os.getenv("AZURE_CHAT_DEPLOYMENT_NAME", "gpt-35-turbo")
        
        # MongoDB Configuration
        self.mongodb_connection_string = os.getenv("MONGODB_CONNECTION_STRING", "mongodb://localhost:27017/")
        self.mongodb_password = os.getenv("MONGODB_PASSWORD", "")
        self.mongodb_database_name = os.getenv("MONGODB_DATABASE_NAME", "rag_documents")
        self.mongodb_collection_name = os.getenv("MONGODB_COLLECTION_NAME", "document_chunks")
        self.vector_search_index_name = os.getenv("VECTOR_SEARCH_INDEX_NAME", "vector_index")
        self.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.7"))
        
        # Replace password placeholder in connection string
        if self.mongodb_password and "<db_password>" in self.mongodb_connection_string:
            self.mongodb_connection_string = self.mongodb_connection_string.replace("<db_password>", self.mongodb_password)
        
        # Processing Configuration
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.top_k_results = int(os.getenv("DEFAULT_TOP_K", "5"))
        
        # Document source configuration
        documents_folder_env = os.getenv("DOCUMENTS_FOLDER", "./documents")
        # Convert relative path to absolute path relative to project root
        if not os.path.isabs(documents_folder_env):
            # Get the project root directory (parent of src directory)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.documents_folder = os.path.join(project_root, documents_folder_env.lstrip('./'))
        else:
            self.documents_folder = documents_folder_env
        
        # Ensure documents folder exists
        os.makedirs(self.documents_folder, exist_ok=True)
        
        # Demo mode configuration
        self.demo_mode = os.getenv("DEMO_MODE", "false").lower() == "true"
        
        # Validate required configurations
        if not self.azure_openai_endpoint or not self.azure_openai_api_key or \
           "your-endpoint" in self.azure_openai_endpoint or "your-api-key" in self.azure_openai_api_key:
            raise ValueError("Azure OpenAI credentials not configured. Please set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in .env file")
        
        # MongoDB connection string is optional (defaults to localhost)
        logger.info(f"MongoDB connection: {self.mongodb_connection_string}")
        logger.info(f"MongoDB database: {self.mongodb_database_name}")
        logger.info(f"MongoDB collection: {self.mongodb_collection_name}")
    
    def get_azure_openai_client(self) -> AzureOpenAI:
        """Get Azure OpenAI client instance"""
        return AzureOpenAI(
            azure_endpoint=self.azure_openai_endpoint,
            api_key=self.azure_openai_api_key,
            api_version=self.azure_openai_api_version
        )
    
    def get_embedding_config(self) -> dict:
        """Get embedding configuration dictionary"""
        return {
            "deployment": self.embedding_deployment,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }
    
    def get_mongodb_config(self) -> dict:
        """Get MongoDB configuration dictionary"""
        return {
            "connection_string": self.mongodb_connection_string,
            "database": self.mongodb_database_name,
            "collection": self.mongodb_collection_name,
            "index_name": self.vector_search_index_name
        }
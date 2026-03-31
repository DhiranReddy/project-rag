"""
Vector store module for the RAG system.
Handles MongoDB operations, embeddings generation, and similarity search.
"""

import time
import logging
from typing import List, Dict, Any

import numpy as np
from pymongo import MongoClient
from openai import AzureOpenAI
from sentence_transformers import SentenceTransformer

from .config import UnifiedRAGConfig

# Set up logging
logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages vector embeddings and similarity search using MongoDB"""
    
    def __init__(self, config: UnifiedRAGConfig):
        self.config = config
        
        # Initialize embedding model based on provider
        if config.use_huggingface:
            # Use local sentence-transformers for Hugging Face embeddings
            logger.info("🔧 Using Hugging Face sentence-transformers for embeddings")
            self.embeddings_client = None
            self.local_embedder = SentenceTransformer(config.huggingface_embedding_model)
        else:
            # Initialize OpenAI client for Azure
            self.embeddings_client = AzureOpenAI(
                api_key=config.azure_openai_api_key,
                api_version=config.azure_openai_api_version,
                azure_endpoint=config.azure_openai_endpoint
            )
            self.local_embedder = None
        
        # Initialize MongoDB connection
        self.mongo_client = None
        self.database = None
        self.collection = None
        
        try:
            # Initialize MongoDB connection
            self.mongo_client = MongoClient(config.mongodb_connection_string)
            
            # Test connection
            self.mongo_client.admin.command('ismaster')
            logger.info("✅ MongoDB connection established")
            
            # Get database and collection
            self.database = self.mongo_client[config.mongodb_database_name]
            self.collection = self.database[config.mongodb_collection_name]
            
            # Create index for efficient querying
            self._ensure_indexes()
            
            logger.info("✅ MongoDB vector store initialized")
            
        except Exception as e:
            logger.error(f"❌ MongoDB initialization failed: {e}")
            logger.info("💡 Make sure MongoDB is running locally or provide a valid connection string")
            raise ConnectionError(f"Failed to connect to MongoDB: {e}")
    
    def _ensure_indexes(self):
        """Create necessary indexes for efficient querying"""
        try:
            # Create text index for metadata searching
            self.collection.create_index([
                ("source_file", 1),
                ("chunk_index", 1)
            ])
            
            # Create index for chunk_id (unique identifier)
            self.collection.create_index("chunk_id", unique=True)
            
            logger.info("✅ MongoDB indexes created/verified")
        except Exception as e:
            logger.warning(f"Index creation warning: {e}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts using Azure or Hugging Face."""
        embeddings = []
        
        try:
            if self.config.use_huggingface and self.local_embedder:
                # Use local sentence-transformers model
                logger.info(
                    "Generating embeddings for %s texts with HF model %s...",
                    len(texts),
                    self.config.huggingface_embedding_model
                )
                embeddings = self.local_embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
                embeddings = embeddings.tolist()  # Convert numpy arrays to lists
                logger.info(f"✅ Generated {len(embeddings)} embeddings using local model")
            else:
                # Use Azure OpenAI for embeddings
                batch_size = 50
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i+batch_size]
                    response = self.embeddings_client.embeddings.create(
                        input=batch,
                        model=self.config.embedding_deployment
                    )
                    batch_embeddings = [data.embedding for data in response.data]
                    embeddings.extend(batch_embeddings)
                    time.sleep(0.1)  # Rate limiting
                    
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
        
        return embeddings
    
    def store_embeddings(self, chunks: List[Dict[str, Any]]) -> bool:
        """Store chunk embeddings in MongoDB"""
        try:
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.generate_embeddings(texts)
            
            # Prepare documents for MongoDB
            documents_to_insert = []
            for chunk, embedding in zip(chunks, embeddings):
                document = {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "embedding": embedding,
                    "source_file": chunk.get("source_file", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "file_hash": chunk.get("file_hash", ""),
                    "timestamp": time.time()
                }
                documents_to_insert.append(document)
            
            # Insert documents to MongoDB (using upsert for updates)
            for doc in documents_to_insert:
                self.collection.replace_one(
                    {"chunk_id": doc["chunk_id"]},
                    doc,
                    upsert=True
                )
            
            logger.info(f"✅ Successfully stored {len(chunks)} chunks in MongoDB")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error storing embeddings: {e}")
            return False
    
    def search_similar(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """Search for similar chunks using MongoDB vector similarity"""
        if top_k is None:
            top_k = self.config.top_k_results
        
        try:
            # Generate query embedding
            query_embedding = self.generate_embeddings([query])[0]
            
            # Get all documents from MongoDB
            all_docs = list(self.collection.find({}, {
                "chunk_id": 1,
                "text": 1,
                "embedding": 1,
                "source_file": 1,
                "chunk_index": 1
            }))
            
            if not all_docs:
                logger.warning("No documents found in MongoDB collection")
                return []
            
            # Calculate cosine similarity for each document
            similarities = []
            for doc in all_docs:
                doc_embedding = doc.get("embedding", [])
                if doc_embedding:
                    # Calculate cosine similarity
                    similarity = self._cosine_similarity(query_embedding, doc_embedding)
                    source_file = doc.get("source_file", doc.get("source", "Unknown"))
                    similarities.append({
                        "chunk_id": doc["chunk_id"],
                        "text": doc["text"],
                        "source_file": source_file,
                        "source": source_file,  # Add both for compatibility
                        "similarity_score": similarity,
                        "chunk_index": doc.get("chunk_index", 0)
                    })
            
            # Sort by similarity and filter by threshold
            similarities.sort(key=lambda x: x["similarity_score"], reverse=True)
            results = [
                result for result in similarities 
                if result["similarity_score"] >= self.config.similarity_threshold
            ]
            
            # Return top_k results
            results = results[:top_k]
            
            logger.info(f"Found {len(results)} relevant chunks (threshold: {self.config.similarity_threshold})")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error searching similar chunks: {e}")
            return []
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            vec1 = np.array(vec1)
            vec2 = np.array(vec2)
            
            # Calculate dot product
            dot_product = np.dot(vec1, vec2)
            
            # Calculate magnitudes
            magnitude1 = np.linalg.norm(vec1)
            magnitude2 = np.linalg.norm(vec2)
            
            # Avoid division by zero
            if magnitude1 == 0 or magnitude2 == 0:
                return 0.0
            
            # Calculate cosine similarity
            similarity = dot_product / (magnitude1 * magnitude2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Get all document chunks from the database"""
        try:
            logger.info("Checking for existing chunks in database...")
            all_docs = list(self.collection.find({}))
            logger.info(f"Found {len(all_docs)} existing chunks in database")
            return all_docs
        except Exception as e:
            logger.error(f"Error retrieving chunks from database: {e}")
            return []
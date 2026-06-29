"""
Vector store module.
Handles MongoDB operations, embeddings generation, and similarity search.
"""

import time
import logging
from typing import List, Dict, Any

import numpy as np
from pymongo import MongoClient
from openai import AzureOpenAI

from .config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages vector embeddings and similarity search using MongoDB."""

    def __init__(self, settings: Settings):
        self.settings = settings

        # Embedding backend
        if settings.model_provider == "huggingface":
            if settings.huggingface_use_inference_api:
                self._embedder = None
                # Create inference endpoint URL
                self._hf_inference_url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{settings.huggingface_embedding_model}"
                logger.info("Using Hugging Face cloud Inference API for embeddings: %s", settings.huggingface_embedding_model)
            else:
                from fastembed import TextEmbedding
                self._embedder = TextEmbedding(settings.huggingface_embedding_model)
                self._hf_inference_url = None
                logger.info("Using local fastembed ONNX embeddings: %s", settings.huggingface_embedding_model)
            self._openai_client = None
        else:
            self._embedder = None
            self._hf_inference_url = None
            self._openai_client = AzureOpenAI(
                api_key=settings.azure_openai_api_key,
                api_version=settings.azure_openai_api_version,
                azure_endpoint=settings.azure_openai_endpoint,
            )

        # MongoDB
        self._client = MongoClient(settings.mongodb_connection_string)
        self._client.admin.command("ismaster")
        self._db = self._client[settings.mongodb_database_name]
        self._col = self._db[settings.mongodb_collection_name]
        self._ensure_indexes()
        logger.info("VectorStore initialized (provider=%s)", settings.model_provider)

    # ── Indexes ──────────────────────────────────────────────

    def _ensure_indexes(self):
        self._col.create_index([("source_file", 1), ("chunk_index", 1)])
        self._col.create_index([("owner_id", 1), ("source_file", 1)])
        self._col.create_index("chunk_id", unique=True)
        self._db["users"].create_index("email", unique=True)

    # ── Embeddings ───────────────────────────────────────────

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        if self._embedder:
            # fastembed returns a generator of numpy arrays, one per text
            return [emb.tolist() for emb in self._embedder.embed(texts)]
        
        # Hugging Face cloud Inference API
        if self._hf_inference_url:
            import requests
            headers = {"Authorization": f"Bearer {self.settings.huggingface_api_token}"}
            # The HF inference api supports batch inputs
            try:
                # Truncate inputs or send in batches of 50 to avoid API request timeouts
                embeddings: List[List[float]] = []
                for i in range(0, len(texts), 50):
                    batch = texts[i : i + 50]
                    resp = requests.post(
                        self._hf_inference_url,
                        headers=headers,
                        json={"inputs": batch, "options": {"wait_for_model": True}},
                        timeout=30
                    )
                    if resp.status_code != 200:
                        raise RuntimeError(f"Hugging Face Inference API error: {resp.status_code} - {resp.text}")
                    embeddings.extend(resp.json())
                return embeddings
            except Exception as e:
                logger.error("Failed generating embeddings via HF Inference API: %s", e)
                raise

        # Azure OpenAI batching
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), 50):
            batch = texts[i : i + 50]
            resp = self._openai_client.embeddings.create(input=batch, model=self.settings.embedding_deployment)
            embeddings.extend([d.embedding for d in resp.data])
        return embeddings

    # ── CRUD ─────────────────────────────────────────────────

    def store_chunks(self, chunks: List[Dict[str, Any]]) -> bool:
        """Generate embeddings and upsert chunks into MongoDB."""
        texts = [c["text"] for c in chunks]
        embeddings = self.generate_embeddings(texts)

        from pymongo import ReplaceOne
        operations = []
        for chunk, emb in zip(chunks, embeddings):
            doc = {
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "embedding": emb,
                "owner_id": chunk.get("owner_id", ""),
                "source_file": chunk.get("source_file", ""),
                "chunk_index": chunk.get("chunk_index", 0),
                "file_hash": chunk.get("file_hash", ""),
                "timestamp": time.time(),
            }
            operations.append(
                ReplaceOne({"chunk_id": chunk["chunk_id"]}, doc, upsert=True)
            )

        if operations:
            self._col.bulk_write(operations, ordered=False)

        logger.info("Stored %d chunks", len(chunks))
        return True

    def is_ingested(self, filename: str, file_hash: str, owner_id: str = "") -> bool:
        if not owner_id or not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        query = {"source_file": filename, "file_hash": file_hash, "owner_id": owner_id}
        return self._col.find_one(query) is not None

    def delete_document_chunks(self, filename: str, owner_id: str = "") -> int:
        if not owner_id or not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        query = {"source_file": filename, "owner_id": owner_id}
        result = self._col.delete_many(query)
        return result.deleted_count

    def get_all_chunks(self, owner_id: str = "") -> List[Dict[str, Any]]:
        if not owner_id or not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        query = {"owner_id": owner_id}
        return list(self._col.find(query, {"_id": 0}))

    def get_unique_sources(self, owner_id: str = "") -> List[str]:
        if not owner_id or not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        query = {"owner_id": owner_id}
        return self._col.distinct("source_file", query)

    # ── Search ───────────────────────────────────────────────

    def search(self, query: str, top_k: int = None, owner_id: str = "") -> List[Dict[str, Any]]:
        """Search for similar chunks. Tries Atlas Vector Search, falls back to in-memory cosine."""
        if not owner_id or not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        top_k = top_k or self.settings.top_k_results
        query_emb = self.generate_embeddings([query])[0]

        # Try Atlas Vector Search first
        try:
            vector_stage = {
                "index": self.settings.vector_search_index_name,
                "path": "embedding",
                "queryVector": query_emb,
                "numCandidates": max(top_k * 10, 100),
                "limit": top_k,
                "filter": {"owner_id": owner_id}
            }
            pipeline = [
                {
                    "$vectorSearch": vector_stage
                },
                {
                    "$project": {
                        "chunk_id": 1,
                        "text": 1,
                        "owner_id": 1,
                        "source_file": 1,
                        "chunk_index": 1,
                        "similarity_score": {"$meta": "vectorSearchScore"},
                    }
                },
            ]
            raw_results = [
                {
                    "chunk_id": d["chunk_id"],
                    "text": d["text"],
                    "owner_id": d.get("owner_id", ""),
                    "source_file": d.get("source_file", "Unknown"),
                    "similarity_score": d.get("similarity_score", 0.0),
                    "chunk_index": d.get("chunk_index", 0),
                }
                for d in self._col.aggregate(pipeline)
            ]
            raw_results = [r for r in raw_results if r["owner_id"] == owner_id]
            results = [r for r in raw_results if r["similarity_score"] >= self.settings.similarity_threshold]
            if results:
                logger.info("Atlas search: %d results above threshold", len(results))
                return results
            logger.info("Atlas search returned 0 results above threshold, trying in-memory cosine fallback")
        except Exception as e:
            logger.warning("Atlas Vector Search unavailable (%s), using fallback", e)

        # Fallback: in-memory cosine similarity
        mongo_query = {"owner_id": owner_id}
        docs = list(self._col.find(mongo_query, {"chunk_id": 1, "text": 1, "embedding": 1, "owner_id": 1, "source_file": 1, "chunk_index": 1}))
        if not docs:
            return []

        scored = []
        q = np.array(query_emb)
        for doc in docs:
            emb = doc.get("embedding", [])
            if not emb:
                continue
            emb_arr = np.array(emb)
            if emb_arr.shape[0] != q.shape[0]:
                continue  # Skip embeddings with mismatched dimensions
            sim = self._cosine_similarity(q, emb_arr)
            scored.append({
                "chunk_id": doc["chunk_id"],
                "text": doc["text"],
                "owner_id": doc.get("owner_id", ""),
                "source_file": doc.get("source_file", "Unknown"),
                "similarity_score": sim,
                "chunk_index": doc.get("chunk_index", 0),
            })
        scored.sort(key=lambda x: x["similarity_score"], reverse=True)
        results = [r for r in scored if r["similarity_score"] >= self.settings.similarity_threshold][:top_k]
        if results:
            logger.info("Fallback search: %d results above threshold", len(results))
            return results
        
        # Fallback: return top scored results anyway if no chunks pass threshold
        fallback_results = scored[:top_k]
        logger.info("Fallback search: 0 results above threshold. Returning top %d results as fallback", len(fallback_results))
        return fallback_results

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

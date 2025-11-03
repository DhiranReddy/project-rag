"""
Workflow module for the RAG system.
Handles LangGraph workflow orchestration and state management.
"""

import os
import time
import logging
from typing import List, Dict, Any, TypedDict, Annotated
from pathlib import Path

from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from .config import UnifiedRAGConfig
from .document_processor import DocumentProcessor
from .vector_store import VectorStoreManager

# Set up logging
logger = logging.getLogger(__name__)


class RAGState(TypedDict):
    """State object for LangGraph RAG workflow"""
    # Input
    user_query: str
    documents_to_process: List[str]
    
    # Document processing
    processed_documents: List[Dict[str, Any]]
    document_chunks: List[Dict[str, Any]]
    embeddings_generated: bool
    
    # Search and retrieval
    search_results: List[Dict[str, Any]]
    relevant_context: str
    
    # Response generation
    messages: Annotated[List, add_messages]
    final_response: str
    confidence_score: float
    
    # Metadata
    processing_step: str
    error_message: str
    timestamp: float
    status: str


class UnifiedRAGWorkflow:
    """LangGraph workflow for the unified RAG system"""
    
    def __init__(self, config: UnifiedRAGConfig):
        self.config = config
        self.document_processor = DocumentProcessor(config)
        self.vector_store = VectorStoreManager(config)
        
        # Initialize chat model
        self.chat_model = AzureChatOpenAI(
            azure_endpoint=config.azure_openai_endpoint,
            api_key=config.azure_openai_api_key,
            api_version=config.azure_openai_api_version,
            azure_deployment=config.chat_deployment,
            temperature=0.3
        )
        
        # Build the workflow
        self.workflow = self._build_workflow()
    
    def _build_workflow(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(RAGState)
        
        # Add nodes
        workflow.add_node("process_documents", self._process_documents_node)
        workflow.add_node("generate_embeddings", self._generate_embeddings_node)
        workflow.add_node("search_relevant_content", self._search_node)
        workflow.add_node("generate_response", self._generate_response_node)
        
        # Add edges
        workflow.add_edge(START, "process_documents")
        workflow.add_edge("process_documents", "generate_embeddings")
        workflow.add_edge("generate_embeddings", "search_relevant_content")
        workflow.add_edge("search_relevant_content", "generate_response")
        workflow.add_edge("generate_response", END)
        
        return workflow.compile()
    
    def _process_documents_node(self, state: RAGState) -> RAGState:
        """Process documents into chunks"""
        logger.info("Processing documents...")
        
        processed_docs = []
        all_chunks = []
        
        for doc_path in state["documents_to_process"]:
            result = self.document_processor.process_document(doc_path)
            processed_docs.append(result)
            
            if result["status"] == "success":
                all_chunks.extend(result["chunks"])
        
        state["processed_documents"] = processed_docs
        state["document_chunks"] = all_chunks
        state["processing_step"] = "documents_processed"
        
        logger.info(f"Processed {len(all_chunks)} total chunks from {len(processed_docs)} documents")
        return state
    
    def _generate_embeddings_node(self, state: RAGState) -> RAGState:
        """Generate and store embeddings"""
        logger.info("Generating embeddings...")
        
        if state["document_chunks"]:
            success = self.vector_store.store_embeddings(state["document_chunks"])
            state["embeddings_generated"] = success
            if success:
                logger.info("✅ Embeddings generated and stored successfully")
            else:
                logger.error("❌ Failed to generate embeddings")
                state["error_message"] = "Failed to generate embeddings"
        else:
            logger.warning("No chunks to process for embeddings")
            state["embeddings_generated"] = False
        
        state["processing_step"] = "embeddings_generated"
        return state
    
    def _search_node(self, state: RAGState) -> RAGState:
        """Search for relevant content"""
        logger.info(f"Searching for relevant content: '{state['user_query']}'")
        
        search_results = self.vector_store.search_similar(
            state["user_query"], 
            top_k=self.config.top_k_results
        )
        
        state["search_results"] = search_results
        
        # Build context from search results
        context_parts = []
        for i, result in enumerate(search_results, 1):
            # Get text and source from the result
            chunk_text = result.get("text", "")
            source = result.get("source_file", "Unknown")
            context_parts.append(f"[Source {i}: {os.path.basename(source)}]\n{chunk_text}")
        
        state["relevant_context"] = "\n\n".join(context_parts)
        state["processing_step"] = "search_completed"
        
        logger.info(f"Found {len(search_results)} relevant chunks")
        return state
    
    def _generate_response_node(self, state: RAGState) -> RAGState:
        """Generate final response using LLM"""
        logger.info("Generating response...")
        
        if not state["relevant_context"]:
            response = f"I couldn't find relevant information to answer: {state['user_query']}"
            confidence = 0.0
        else:
            if self.config.demo_mode:
                # Mock response for demo
                context_length = len(state["relevant_context"])
                sources_count = len(state["search_results"])
                
                response = f"""Based on the {sources_count} relevant sources I found in your documents, here's what I can tell you about "{state['user_query']}":

🎭 [DEMO MODE - Mock Response]

The documents contain approximately {context_length} characters of relevant information. In a fully configured system, I would provide a comprehensive answer by analyzing the content from:

{', '.join([f"[Source {i+1}]" for i in range(sources_count)])}

To see the actual AI-generated responses, please configure your Azure OpenAI credentials in the .env file.

Key capabilities in this system:
✅ Document processing and chunking
✅ Vector embedding generation  
✅ Semantic similarity search
✅ LangGraph workflow orchestration
✅ Multi-source context aggregation"""
                
                confidence = min(0.8 if sources_count > 0 else 0.2, 1.0)
                
            else:
                # Real LLM response generation
                prompt = ChatPromptTemplate.from_messages([
                    ("system", """You are a helpful AI assistant that provides accurate, comprehensive answers based on the provided context.

Guidelines:
- Use only information from the provided context
- Cite sources using [Source X] format
- Be specific and detailed
- If the context doesn't fully answer the question, acknowledge limitations
- Structure your answer clearly

Context:
{context}"""),
                    ("human", "Question: {question}\n\nPlease provide a comprehensive answer based on the context.")
                ])
                
                try:
                    response_msg = self.chat_model.invoke(
                        prompt.format_messages(
                            context=state["relevant_context"],
                            question=state["user_query"]
                        )
                    )
                    response = response_msg.content
                    
                    # Calculate confidence based on search results
                    if state["search_results"]:
                        avg_score = sum(r["similarity_score"] for r in state["search_results"]) / len(state["search_results"])
                        confidence = min(avg_score, 1.0)
                    else:
                        confidence = 0.0
                    
                except Exception as e:
                    logger.error(f"Error generating response: {e}")
                    response = f"Error generating response: {str(e)}"
                    confidence = 0.0
        
        state["final_response"] = response
        state["confidence_score"] = confidence
        state["processing_step"] = "response_generated"
        state["timestamp"] = time.time()
        
        return state
    
    def process_query(self, query: str, documents: List[str] = None) -> Dict[str, Any]:
        """Process a query through the complete workflow"""
        
        # Use documents from the documents folder if none provided
        if not documents:
            documents_folder = self.config.documents_folder
            if not os.path.exists(documents_folder):
                logger.error(f"Documents folder not found: {documents_folder}")
                return {
                    "query": query,
                    "response": f"Documents folder not found: {documents_folder}",
                    "confidence_score": 0.0,
                    "sources_used": 0,
                    "processing_steps": "error",
                    "documents_processed": 0,
                    "chunks_created": 0,
                    "status": "error"
                }
            
            documents = []
            # Look for all supported document files in the documents folder
            for ext in ['*.txt', '*.pdf', '*.docx', '*.csv', '*.md', '*.html']:
                documents.extend(Path(documents_folder).glob(ext))
            documents = [str(doc) for doc in documents]
            
            if not documents:
                logger.warning(f"No supported documents found in {documents_folder}")
                return {
                    "query": query,
                    "response": f"No supported documents (txt, pdf, docx, csv, md, html) found in {documents_folder}. Please add documents to process.",
                    "confidence_score": 0.0,
                    "sources_used": 0,
                    "processing_steps": "no_documents",
                    "documents_processed": 0,
                    "chunks_created": 0,
                    "status": "warning"
                }
            
            logger.info(f"📁 Found {len(documents)} documents in {documents_folder}")
        
        # Initialize state
        initial_state = RAGState(
            user_query=query,
            documents_to_process=documents,
            processed_documents=[],
            document_chunks=[],
            embeddings_generated=False,
            search_results=[],
            relevant_context="",
            messages=[],
            final_response="",
            confidence_score=0.0,
            processing_step="initialized",
            error_message="",
            timestamp=time.time()
        )
        
        try:
            # Run the workflow
            final_state = self.workflow.invoke(initial_state)
            
            return {
                "query": query,
                "response": final_state["final_response"],
                "confidence_score": final_state["confidence_score"],
                "sources_used": len(final_state["search_results"]),
                "processing_steps": final_state["processing_step"],
                "documents_processed": len(final_state["processed_documents"]),
                "chunks_created": len(final_state["document_chunks"]),
                "documents_folder": self.config.documents_folder,
                "vector_store": "MongoDB",
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"Error in workflow: {e}")
            return {
                "query": query,
                "response": f"Error processing query: {str(e)}",
                "confidence_score": 0.0,
                "sources_used": 0,
                "processing_steps": "error",
                "documents_processed": 0,
                "chunks_created": 0,
                "status": "error"
            }
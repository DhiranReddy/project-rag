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
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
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
    force_rechunk: bool
    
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
    response_source: str  # 'documents', 'model_knowledge', or 'mixed'
    sources_used: List[str]  # List of document sources used
    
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
        
        # Initialize chat model based on provider
        if config.use_azure:
            self.chat_model = AzureChatOpenAI(
                azure_endpoint=config.azure_openai_endpoint,
                api_key=config.azure_openai_api_key,
                api_version=config.azure_openai_api_version,
                azure_deployment=config.chat_deployment,
                temperature=config.model_temperature
            )
        else:
            llm = HuggingFaceEndpoint(
                repo_id=config.huggingface_chat_model,
                huggingfacehub_api_token=config.huggingface_api_token,
                task=config.huggingface_task,
                temperature=config.model_temperature,
                max_new_tokens=1024
            )
            self.chat_model = ChatHuggingFace(llm=llm)

        logger.info(
            "Chat model initialized with provider=%s",
            config.model_provider
            )
        
        # Build split workflows
        self.ingestion_workflow = self._build_ingestion_workflow()
        self.query_workflow = self._build_query_workflow()
        # Keep self.workflow referencing query workflow for backwards compatibility
        self.workflow = self.query_workflow
    
    def _build_ingestion_workflow(self):
        """Build the LangGraph workflow for document ingestion"""
        workflow = StateGraph(RAGState)
        
        # Add ingestion nodes
        workflow.add_node("process_documents", self._process_documents_node)
        workflow.add_node("generate_embeddings", self._generate_embeddings_node)
        
        # Add ingestion edges
        workflow.add_edge(START, "process_documents")
        workflow.add_edge("process_documents", "generate_embeddings")
        workflow.add_edge("generate_embeddings", END)
        
        return workflow.compile()
        
    def _build_query_workflow(self):
        """Build the LangGraph workflow for queries"""
        workflow = StateGraph(RAGState)
        
        # Add query nodes
        workflow.add_node("search_relevant_content", self._search_node)
        workflow.add_node("generate_response", self._generate_response_node)
        
        # Add query edges
        workflow.add_edge(START, "search_relevant_content")
        workflow.add_edge("search_relevant_content", "generate_response")
        workflow.add_edge("generate_response", END)
        
        return workflow.compile()
    
    def _process_documents_node(self, state: RAGState) -> RAGState:
        """Process documents into chunks incrementally"""
        logger.info("Processing documents incrementally...")
        
        processed_docs = []
        chunks_to_embed = []
        
        # Check if we should force rechunk
        force_rechunk = state.get("force_rechunk", False)
        
        for doc_path in state["documents_to_process"]:
            filename = os.path.basename(doc_path)
            try:
                # 1. Chunk document and get hash (lightweight)
                result = self.document_processor.process_document(doc_path)
                
                if result["status"] != "success":
                    logger.error(f"❌ Failed to process document {filename}: {result.get('error', 'Unknown error')}")
                    result["ingest_status"] = "error"
                    processed_docs.append(result)
                    continue
                
                file_hash = result["file_hash"]
                
                # 2. Check if already ingested in database
                is_ingested = self.vector_store.is_file_already_ingested(filename, file_hash)
                
                if is_ingested and not force_rechunk:
                    logger.info(f"✅ Document {filename} is up to date, skipping")
                    result["ingest_status"] = "skipped"
                    processed_docs.append(result)
                else:
                    # 3. New/Modified file or force_rechunk: delete old chunks
                    logger.info(f"📝 Document {filename} is new, modified, or forced. Ingesting...")
                    self.vector_store.delete_document_chunks(filename)
                    chunks_to_embed.extend(result["chunks"])
                    result["ingest_status"] = "ingested"
                    processed_docs.append(result)
                    
            except Exception as e:
                logger.error(f"❌ Error processing document {filename}: {e}")
                processed_docs.append({
                    "chunks": [],
                    "file_hash": "",
                    "error": str(e),
                    "status": "error",
                    "source_file": filename,
                    "ingest_status": "error"
                })
        
        state["processed_documents"] = processed_docs
        state["document_chunks"] = chunks_to_embed
        state["processing_step"] = "documents_processed"
        
        logger.info(f"Processed {len(chunks_to_embed)} new/modified chunks from {len(processed_docs)} documents")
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
        
        # Extract unique source files from search results
        source_files = []
        for result in search_results:
            source = result.get("source_file", result.get("source", "Unknown"))
            if source and source != "Unknown":
                # Get just the filename from the full path
                source_filename = os.path.basename(source)
                if source_filename not in source_files:
                    source_files.append(source_filename)
        
        state["sources_used"] = source_files if source_files else ["Unknown"]
        
        # Build context from search results
        context_parts = []
        for i, result in enumerate(search_results, 1):
            # Get text and source from the result
            chunk_text = result.get("text", "")
            source = result.get("source_file", result.get("source", "Unknown"))
            source_name = os.path.basename(source) if source != "Unknown" else "Unknown"
            context_parts.append(f"[Source {i}: {source_name}]\n{chunk_text}")
        
        state["relevant_context"] = "\n\n".join(context_parts)
        state["processing_step"] = "search_completed"
        
        logger.info(f"Found {len(search_results)} relevant chunks from {len(source_files)} documents")
        return state
    
    def _generate_response_node(self, state: RAGState) -> RAGState:
        """Generate final response using LLM - STRICT RAG: Only answer based on document chunks"""
        logger.info("Generating response using strict RAG approach...")
        
        question = state["user_query"]
        context = state.get("relevant_context", "")
        search_results = state.get("search_results", [])
        
        # Get sources from state (already extracted in search node)
        sources_used = state.get("sources_used", [])
        response_source = "no_relevant_docs"  # Default when no docs found
        
        # STRICT RAG: Only generate responses if we have relevant document context
        if not context or not search_results:
            # No relevant documents found - inform user instead of using general knowledge
            response = f"""I couldn't find relevant information in your documents to answer: "{question}"

🔍 **Search Results**: No relevant document chunks found in your knowledge base.

**Suggestions:**
- Try rephrasing your question with different keywords
- Check if the information exists in your documents
- Add more relevant documents to your knowledge base

📄 **Source**: No relevant documents found | Confidence: 0%"""
            
            confidence = 0.0
            response_source = "no_relevant_docs"
            sources_used = ["Unknown"]
            
        else:
            # We have relevant context - proceed with RAG generation
            if self.config.demo_mode:
                # Demo mode with source indicators
                context_length = len(context)
                sources_count = len(search_results)
                
                response = f"""Based on the {sources_count} relevant document chunks I found, here's what I can tell you about "{question}":

🎭 [DEMO MODE - RAG Response]

I found approximately {context_length} characters of relevant information from your documents:

**Sources Found:**
{chr(10).join([f"📄 {source}" for source in sources_used[:5]])}

In a fully configured system, I would analyze this content and provide a comprehensive answer synthesizing information from these {sources_count} relevant chunks.

**RAG Process:**
✅ Document chunks retrieved: {sources_count}
✅ Context assembled: {context_length} characters  
✅ Sources identified: {len(sources_used)}
✅ Ready for LLM synthesis

📄 **Source**: Document-based RAG response from {sources_count} chunk(s)"""
                
                confidence = min(0.8 if sources_count > 0 else 0.0, 1.0)
                response_source = "documents"
                
            else:
                # Real LLM response generation - STRICT RAG MODE
                avg_score = sum(r["similarity_score"] for r in search_results) / len(search_results)
                confidence = min(avg_score, 1.0)
                
                # Only proceed if we have meaningful similarity scores
                if avg_score < 0.2:  # Very low similarity - might not be relevant
                    response = f"""I found some documents, but they don't seem highly relevant to your question: "{question}"

**Document chunks found**: {len(search_results)}
**Average relevance score**: {avg_score:.1%}
**Sources**: {', '.join(sources_used[:3])}{"..." if len(sources_used) > 3 else ""}

The content I found has low relevance to your question. Please try:
- Rephrasing your question with different keywords
- Being more specific about what you're looking for
- Checking if this information exists in your documents

📄 **Source**: Low-relevance documents found | Confidence: {confidence:.1%}"""
                    response_source = "no_relevant_docs"
                    
                else:
                    # High enough relevance - generate RAG response
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", """You are a RAG (Retrieval-Augmented Generation) assistant. You MUST base your answer EXCLUSIVELY on the provided document context.

STRICT RULES:
- ONLY use information from the provided document context
- DO NOT add any general knowledge or information not in the context
- If the context doesn't contain enough information, say so explicitly
- Cite specific parts of the context using quotes
- Structure your answer clearly with the available information
- Use [Source: filename] to cite specific documents when possible

Document Context:
{context}"""),
                        ("human", """Question: {question}

Please provide a comprehensive answer based ONLY on the document context provided. Do not add any information from your general knowledge.""")
                    ])
                    
                    try:
                        response_msg = self.chat_model.invoke(
                            prompt.format_messages(
                                context=context,
                                question=question
                            )
                        )
                        raw_response = response_msg.content
                        
                        # Add source tracking footer
                        source_indicator = f"\n\n📄 **Source**: RAG response from {len(sources_used)} document(s) | Confidence: {confidence:.1%}\n**Documents used**: {', '.join(sources_used[:5])}{'...' if len(sources_used) > 5 else ''}"
                        
                        response = raw_response + source_indicator
                        response_source = "documents"
                        
                    except Exception as e:
                        logger.error(f"Error generating RAG response: {e}")
                        response = f"Error generating response from documents: {str(e)}"
                        confidence = 0.0
                        response_source = "error"
                        sources_used = ["Unknown"]
        
        # Update state with enhanced tracking
        state["final_response"] = response
        state["confidence_score"] = confidence
        state["response_source"] = response_source
        state["sources_used"] = sources_used
        state["processing_step"] = "response_generated"
        state["timestamp"] = time.time()
        
        logger.info(f"RAG Response generated - Source: {response_source}, Confidence: {confidence:.2f}, Documents used: {len(sources_used)}")
        
        return state
    
    async def process_query(self, query: str, documents: List[str] = None) -> Dict[str, Any]:
        """Process a query through the query workflow only (retrieval + generation)"""
        # Initialize state for the query workflow
        initial_state = RAGState(
            user_query=query,
            documents_to_process=[], # Ingestion skipped during queries
            force_rechunk=False,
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
            # Run ONLY the query workflow (search + generation)
            final_state = self.query_workflow.invoke(initial_state)
            
            # Fetch existing metrics to report database status accurately
            existing_chunks = self.vector_store.get_all_chunks()
            unique_source_files = set(chunk.get("source_file", "") for chunk in existing_chunks)
            if "" in unique_source_files:
                unique_source_files.remove("")
            
            return {
                "query": query,
                "response": final_state["final_response"],
                "confidence_score": final_state["confidence_score"],
                "sources_used": len(final_state["search_results"]),
                "response_source": final_state.get("response_source", "unknown"),
                "source_files": final_state.get("sources_used", []),
                "processing_steps": final_state["processing_step"],
                "documents_processed": len(unique_source_files),
                "chunks_created": len(existing_chunks),
                "documents_folder": self.config.documents_folder,
                "vector_store": "MongoDB",
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"Error in query workflow: {e}")
            return {
                "query": query,
                "response": f"Error processing query: {str(e)}",
                "confidence_score": 0.0,
                "sources_used": 0,
                "response_source": "error",
                "source_files": [],
                "processing_steps": "error",
                "documents_processed": 0,
                "chunks_created": 0,
                "status": "error"
            }
    
    async def initialize_documents(self, force_rechunk: bool = False) -> Dict[str, Any]:
        """
        Initialize and chunk all available documents during startup or when triggered.
        Runs the ingestion workflow incrementally to process only new/changed documents.
        """
        logger.info("🚀 Starting document initialization and chunking...")
        
        try:
            # Get all available documents from local folder
            documents = await self._discover_all_documents()
            
            if not documents:
                logger.warning("⚠️ No documents found in local documents folder")
                return {
                    "status": "warning", 
                    "message": "No documents found",
                    "chunks_found": 0,
                    "action": "no_documents"
                }
            
            logger.info(f"📄 Found {len(documents)} documents to check/process")
            
            # Prepare state for ingestion workflow
            initial_state = RAGState(
                user_query="",
                documents_to_process=documents,
                force_rechunk=force_rechunk,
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
            
            # Run the ingestion workflow
            final_state = self.ingestion_workflow.invoke(initial_state)
            
            # Check results
            processed_docs = final_state.get("processed_documents", [])
            chunks_created = len(final_state.get("document_chunks", []))
            embeddings_generated = final_state.get("embeddings_generated", False)
            
            ingested_count = sum(1 for d in processed_docs if d.get("ingest_status") == "ingested")
            skipped_count = sum(1 for d in processed_docs if d.get("ingest_status") == "skipped")
            error_count = sum(1 for d in processed_docs if d.get("ingest_status") == "error")
            
            existing_chunks = self.vector_store.get_all_chunks()
            
            if chunks_created > 0 and embeddings_generated:
                return {
                    "status": "success",
                    "message": f"Successfully processed {ingested_count} documents (skipped {skipped_count}, errors {error_count})",
                    "documents_processed": ingested_count,
                    "chunks_created": chunks_created,
                    "chunks_found": len(existing_chunks),
                    "action": "chunked"
                }
            elif chunks_created == 0 and not error_count:
                return {
                    "status": "success",
                    "message": f"All {skipped_count} documents are already up to date",
                    "documents_processed": 0,
                    "chunks_created": 0,
                    "chunks_found": len(existing_chunks),
                    "action": "skipped"
                }
            else:
                return {
                    "status": "warning" if error_count > 0 else "success",
                    "message": f"Document initialization completed: {skipped_count} skipped, {ingested_count} ingested, {error_count} errors",
                    "documents_processed": ingested_count,
                    "chunks_created": chunks_created,
                    "chunks_found": len(existing_chunks),
                    "action": "warning" if error_count > 0 else "skipped"
                }
                
        except Exception as e:
            logger.error(f"❌ Error during document initialization: {e}")
            return {
                "status": "error",
                "message": f"Error during initialization: {str(e)}",
                "action": "error"
            }
    
    async def _discover_all_documents(self) -> List[str]:
        """Discover all available documents from local folder"""
        documents = []
        
        # Check local documents folder
        documents_folder = self.config.documents_folder
        if os.path.exists(documents_folder):
            logger.info(f"🔍 Checking local documents folder: {documents_folder}")
            supported_extensions = ['.txt', '.pdf', '.docx', '.md', '.csv', '.html', '.htm']
            
            for file_path in Path(documents_folder).rglob('*'):
                if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                    if not file_path.name.startswith('.'):  # Skip hidden files
                        documents.append(str(file_path))
                        logger.info(f"📄 Found local document: {file_path.name}")
        else:
            logger.warning(f"Documents folder not found: {documents_folder}")
        
        logger.info(f"📊 Total documents discovered: {len(documents)}")
        return documents
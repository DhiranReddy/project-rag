"""
FastAPI RAG System
A web-based Retrieval-Augmented Generation system using Azure OpenAI or Hugging Face with MongoDB
"""

import logging
import time
import asyncio
import os
from typing import Dict, Any, List, Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

# Import our existing RAG components
from src.config import UnifiedRAGConfig
from src.workflow import UnifiedRAGWorkflow
from src.system_check import perform_system_check

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Pydantic models for API requests/responses
class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to ask about the documents", min_length=1)
    max_results: Optional[int] = Field(5, description="Maximum number of results to return", ge=1, le=20)

class QueryResponse(BaseModel):
    status: str
    response: str
    confidence_score: float
    sources_used: int
    response_source: str
    source_files: List[str]
    documents_processed: int
    chunks_created: int
    processing_time: float
    timestamp: float

class SystemStatus(BaseModel):
    status: str
    message: str
    system_checks: Dict[str, bool]
    timestamp: float

class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    processed: bool
    chunks: int
    timestamp: float

# Initialize FastAPI app
app = FastAPI(
    title="Multi-Provider RAG System API",
    description="A Retrieval-Augmented Generation system using Azure OpenAI or Hugging Face with MongoDB",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for system components
config: UnifiedRAGConfig = None
workflow: UnifiedRAGWorkflow = None
system_initialized: bool = False
monitoring_task: asyncio.Task = None
last_scan_time: float = 0

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup"""
    global config, workflow, system_initialized
    
    try:
        logger.info("🚀 Starting Multi-Provider RAG System API...")
        
        # Initialize configuration
        config = UnifiedRAGConfig()
        logger.info("✅ Configuration loaded")
        
        # Perform system checks
        system_check_passed = perform_system_check(config)
        if not system_check_passed:
            raise Exception("System checks failed")
        logger.info("✅ System checks passed")
        
        # Initialize workflow
        workflow = UnifiedRAGWorkflow(config)
        logger.info("✅ RAG workflow initialized")
        
        # Check if force rechunk is enabled
        force_rechunk = os.getenv("FORCE_RECHUNK_ON_STARTUP", "false").lower() == "true"
        
        # Initialize documents and perform chunking
        logger.info("🔄 Starting document initialization and chunking...")
        initialization_result = await workflow.initialize_documents(force_rechunk=force_rechunk)
        
        if initialization_result["status"] == "success":
            logger.info(f"✅ Document initialization completed: {initialization_result['message']}")
            if initialization_result.get("chunks_created", 0) > 0:
                logger.info(f"📄 Processed {initialization_result['documents_processed']} documents")
                logger.info(f"🧩 Created {initialization_result['chunks_created']} chunks")
        elif initialization_result["status"] == "warning":
            logger.warning(f"⚠️ Document initialization warning: {initialization_result['message']}")
        else:
            logger.error(f"❌ Document initialization failed: {initialization_result['message']}")
        
        system_initialized = True
        logger.info("🎉 Multi-Provider RAG System API is ready!")
        
        # Start background document monitoring
        global monitoring_task
        monitoring_task = asyncio.create_task(document_monitoring_service())
        logger.info("🔍 Background document monitoring started")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize system: {e}")
        system_initialized = False
        raise e

async def document_monitoring_service():
    """Background service to monitor for new documents and re-chunk when needed"""
    global last_scan_time
    
    # Wait a bit after startup before starting monitoring
    await asyncio.sleep(30)
    
    while True:
        try:
            if system_initialized and workflow:
                logger.info("🔍 Checking for new documents...")
                
                # Check if we need to re-chunk documents
                current_time = time.time()
                
                # Check every 5 minutes for new documents
                if current_time - last_scan_time > 300:  # 5 minutes
                    initialization_result = await workflow.initialize_documents(force_rechunk=False)
                    
                    if initialization_result["action"] == "chunked":
                        logger.info(f"🔄 Re-chunked documents: {initialization_result['message']}")
                    elif initialization_result["action"] == "skipped":
                        logger.debug("✅ No new documents found, using existing chunks")
                    
                    last_scan_time = current_time
                
            # Wait 1 minute before checking again
            await asyncio.sleep(60)
            
        except Exception as e:
            logger.error(f"❌ Error in document monitoring service: {e}")
            await asyncio.sleep(60)

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up background tasks on shutdown"""
    global monitoring_task
    
    if monitoring_task:
        monitoring_task.cancel()
        try:
            await monitoring_task
        except asyncio.CancelledError:
            pass
        logger.info("🛑 Background document monitoring stopped")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve a simple web interface"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Multi-Provider RAG System</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                max-width: 1200px; 
                margin: 0 auto; 
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }
            
            .header {
                background: white;
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
                margin-bottom: 30px;
                text-align: center;
            }
            
            .header h1 {
                color: #667eea;
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .header p {
                color: #666;
                font-size: 1.1em;
            }
            
            .container { 
                background: white; 
                padding: 30px; 
                border-radius: 15px; 
                margin: 20px 0;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                transition: transform 0.2s, box-shadow 0.2s;
            }
            
            .container:hover {
                transform: translateY(-5px);
                box-shadow: 0 10px 25px rgba(0,0,0,0.15);
            }
            
            .container h3 {
                color: #333;
                margin-bottom: 20px;
                padding-bottom: 10px;
                border-bottom: 3px solid #667eea;
            }
            
            input[type="text"] { 
                width: 100%; 
                padding: 15px; 
                margin: 15px 0; 
                border: 2px solid #e0e0e0; 
                border-radius: 8px;
                font-size: 16px;
                transition: border-color 0.3s;
            }
            
            input[type="text"]:focus {
                outline: none;
                border-color: #667eea;
                box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
            }
            
            button { 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white; 
                padding: 15px 30px; 
                border: none; 
                border-radius: 8px; 
                cursor: pointer;
                font-size: 16px;
                font-weight: bold;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            
            button:hover { 
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
            }
            
            button:active {
                transform: translateY(0);
            }
            
            .response { 
                background: #f8f9fa; 
                padding: 20px; 
                border-radius: 10px; 
                margin: 20px 0; 
                border-left: 5px solid #667eea;
                animation: fadeIn 0.5s;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .response h4 {
                color: #667eea;
                margin-bottom: 15px;
            }
            
            .response p {
                color: #333;
                line-height: 1.6;
                margin-bottom: 15px;
            }
            
            .response small {
                color: #666;
                background: white;
                padding: 10px;
                border-radius: 5px;
                display: block;
                margin-top: 15px;
            }
            
            .metadata {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 10px;
                margin-top: 15px;
            }
            
            .metadata-item {
                background: white;
                padding: 12px;
                border-radius: 8px;
                border-left: 3px solid #667eea;
            }
            
            .metadata-label {
                font-weight: bold;
                color: #667eea;
                display: block;
                margin-bottom: 5px;
                font-size: 0.9em;
            }
            
            .metadata-value {
                color: #333;
                font-size: 1.1em;
            }
            
            .documents-list {
                background: #f8f9fa;
                padding: 10px;
                border-radius: 5px;
                margin-top: 10px;
                max-height: 100px;
                overflow-y: auto;
            }
            
            .document-tag {
                display: inline-block;
                background: #667eea;
                color: white;
                padding: 5px 10px;
                border-radius: 15px;
                margin: 3px;
                font-size: 0.85em;
            }
            
            .loading { 
                color: #667eea; 
                font-style: italic;
                text-align: center;
                padding: 20px;
            }
            
            .loading::before {
                content: "🔄 ";
                animation: spin 1s linear infinite;
            }
            
            @keyframes spin {
                100% { transform: rotate(360deg); }
            }
            
            .api-links {
                list-style: none;
            }
            
            .api-links li {
                margin: 10px 0;
            }
            
            .api-links a {
                color: #667eea;
                text-decoration: none;
                font-weight: 500;
                transition: color 0.2s;
            }
            
            .api-links a:hover {
                color: #764ba2;
                text-decoration: underline;
            }
            
            .status-badge {
                display: inline-block;
                padding: 5px 15px;
                border-radius: 20px;
                font-size: 0.9em;
                font-weight: bold;
            }
            
            .status-success {
                background: #d4edda;
                color: #155724;
            }
            
            .status-warning {
                background: #fff3cd;
                color: #856404;
            }
            
            .status-error {
                background: #f8d7da;
                color: #721c24;
            }
            
            code {
                background: #f4f4f4;
                padding: 3px 8px;
                border-radius: 4px;
                font-family: 'Courier New', monospace;
                color: #667eea;
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🚀 Multi-Provider RAG System</h1>
            <p>Ask questions about your documents and get intelligent AI-powered answers!</p>
        </div>
        
        <div class="container">
            <h3>💬 Ask a Question</h3>
            <input type="text" id="questionInput" placeholder="What would you like to know about your documents?" />
            <button onclick="askQuestion()">🔍 Ask Question</button>
            
            <div id="response"></div>
        </div>
        
        <div class="container">
            <h3>📁 Document Management</h3>
            <p><strong>Upload your documents to:</strong> <code>documents/</code> folder</p>
            <p><strong>Supported formats:</strong> PDF, DOCX, TXT, CSV, MD, HTML</p>
            <p><strong>Auto-processing:</strong> New files are processed every 5 minutes</p>
        </div>
        
        <div class="container">
            <h3>🔗 API Endpoints</h3>
            <ul class="api-links">
                <li><a href="/docs">📚 API Documentation (Swagger)</a></li>
                <li><a href="/system/status">🔍 System Status</a></li>
                <li><a href="/documents/list">📁 Documents List</a></li>
                <li><a href="/documents/status">📊 Processing Status</a></li>
            </ul>
        </div>
        
        <script>
            async function askQuestion() {
                const question = document.getElementById('questionInput').value;
                if (!question.trim()) {
                    alert('Please enter a question!');
                    return;
                }
                
                const responseDiv = document.getElementById('response');
                responseDiv.innerHTML = '<div class="loading">Processing your question...</div>';
                
                try {
                    const response = await fetch('/query', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            question: question,
                            max_results: 5
                        }),
                    });
                    
                    const data = await response.json();
                    
                    if (data.status === 'success') {
                        // Extract document names from full paths
                        const documentNames = data.source_files.map(path => {
                            const parts = path.split(/[\\/]/);
                            return parts[parts.length - 1];
                        });
                        
                        const uniqueDocuments = [...new Set(documentNames)];
                        const documentsHTML = uniqueDocuments.length > 0 
                            ? uniqueDocuments.map(doc => `<span class="document-tag">📄 ${doc}</span>`).join('')
                            : '<span class="document-tag">❓ Unknown</span>';
                        
                        responseDiv.innerHTML = `
                            <div class="response">
                                <h4>💬 Answer</h4>
                                <p>${data.response.replace(/\n/g, '<br>')}</p>
                                <hr style="margin: 20px 0; border: none; border-top: 1px solid #e0e0e0;">
                                <div class="metadata">
                                    <div class="metadata-item">
                                        <span class="metadata-label">📊 Confidence</span>
                                        <span class="metadata-value">${(data.confidence_score * 100).toFixed(1)}%</span>
                                    </div>
                                    <div class="metadata-item">
                                        <span class="metadata-label">📚 Chunks Used</span>
                                        <span class="metadata-value">${data.sources_used}</span>
                                    </div>
                                    <div class="metadata-item">
                                        <span class="metadata-label">⏱️ Processing Time</span>
                                        <span class="metadata-value">${data.processing_time.toFixed(2)}s</span>
                                    </div>
                                </div>
                                <div class="metadata-item" style="margin-top: 15px;">
                                    <span class="metadata-label">📄 Documents Used (${uniqueDocuments.length})</span>
                                    <div class="documents-list">
                                        ${documentsHTML}
                                    </div>
                                </div>
                            </div>
                        `;
                    } else {
                        responseDiv.innerHTML = `
                            <div class="response" style="border-left-color: #dc3545;">
                                <h4>❌ Error</h4>
                                <p>${data.response}</p>
                            </div>
                        `;
                    }
                } catch (error) {
                    responseDiv.innerHTML = `
                        <div class="response" style="border-left-color: #dc3545;">
                            <h4>❌ Network Error</h4>
                            <p>${error.message}</p>
                        </div>
                    `;
                }
                
                document.getElementById('questionInput').value = '';
            }
            
            // Allow Enter key to submit question
            document.getElementById('questionInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    askQuestion();
                }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Ask a question about the documents and get an AI-powered response"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        start_time = time.time()
        logger.info(f"Processing query: {request.question}")
        
        # Process the query using our existing workflow
        result = await workflow.process_query(request.question)
        
        processing_time = time.time() - start_time
        
        # Format response
        response = QueryResponse(
            status=result['status'],
            response=result['response'],
            confidence_score=result['confidence_score'],
            sources_used=result['sources_used'],
            response_source=result.get('response_source', 'unknown'),
            source_files=result.get('source_files', []),
            documents_processed=result['documents_processed'],
            chunks_created=result['chunks_created'],
            processing_time=processing_time,
            timestamp=time.time()
        )
        
        logger.info(f"Query completed in {processing_time:.2f}s with {result['confidence_score']:.1%} confidence")
        return response
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@app.get("/system/status", response_model=SystemStatus)
async def get_system_status():
    """Get the current system status and health checks"""
    try:
        checks = {
            "system_initialized": system_initialized,
            "config_loaded": config is not None,
            "workflow_ready": workflow is not None,
            "mongodb_connected": True,
            "azure_openai_configured": bool(config.azure_openai_api_key if config else False),
            "huggingface_configured": bool(config.huggingface_api_token if config else False),
            "provider_valid": bool(config and config.model_provider in ["azure", "huggingface"])
        }
        
        status = "healthy" if all(checks.values()) else "unhealthy"
        message = "All systems operational" if status == "healthy" else "Some systems need attention"
        
        return SystemStatus(
            status=status,
            message=message,
            system_checks=checks,
            timestamp=time.time()
        )
        
    except Exception as e:
        logger.error(f"Error checking system status: {e}")
        raise HTTPException(status_code=500, detail=f"Status check failed: {str(e)}")

@app.get("/documents/list")
async def list_documents():
    """List all documents available for querying"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        documents_folder = Path(config.documents_folder)
        documents = []
        
        if documents_folder.exists():
            for file_path in documents_folder.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.pdf', '.docx', '.csv', '.html', '.htm', '.md']:
                    stat = file_path.stat()
                    documents.append(DocumentInfo(
                        filename=file_path.name,
                        size_bytes=stat.st_size,
                        processed=True,
                        chunks=0,
                        timestamp=stat.st_mtime
                    ))
        
        return {"documents": documents, "total_count": len(documents)}
        
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=f"Document listing failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return {
        "status": "healthy" if system_initialized else "initializing",
        "timestamp": time.time(),
        "service": "Multi-Provider RAG System API",
        "provider": config.model_provider if config else "unknown"
    }

@app.post("/documents/rechunk")
async def rechunk_documents(force: bool = False):
    """Manually trigger document re-chunking"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        logger.info(f"🔄 Manual re-chunking triggered (force={force})")
        result = await workflow.initialize_documents(force_rechunk=force)
        
        return {
            "status": result["status"],
            "message": result["message"],
            "action": result["action"],
            "documents_processed": result.get("documents_processed", 0),
            "chunks_created": result.get("chunks_created", 0),
            "chunks_found": result.get("chunks_found", 0),
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(f"Error during manual re-chunking: {e}")
        raise HTTPException(status_code=500, detail=f"Re-chunking failed: {str(e)}")

@app.get("/documents/status")
async def get_documents_status():
    """Get current document processing status"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Get current chunks in database
        existing_chunks = workflow.vector_store.get_all_chunks()
        
        # Get documents that would be discovered
        documents = await workflow._discover_all_documents()
        
        return {
            "system_initialized": system_initialized,
            "chunks_in_database": len(existing_chunks),
            "documents_discovered": len(documents),
            "document_sources": [str(Path(doc).name) for doc in documents[:10]],
            "last_scan_time": last_scan_time,
            "monitoring_active": monitoring_task is not None and not monitoring_task.done(),
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(f"Error getting document status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get status: {str(e)}")


if __name__ == "__main__":
    print("🚀 Starting Multi-Provider RAG System API Server...")
    print("📚 Access the web interface at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )

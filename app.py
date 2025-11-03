"""
FastAPI RAG System
A web-based Retrieval-Augmented Generation system using Azure OpenAI and MongoDB
"""

import logging
import time
from typing import Dict, Any, List, Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

# Import our existing RAG components
from src.config import UnifiedRAGConfig
from src.workflow import UnifiedRAGWorkflow
from src.system_check import perform_system_check
from src.url_document_loader import URLDocumentLoader, GitHubDocumentManager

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

class URLDocumentRequest(BaseModel):
    urls: List[str] = Field(..., description="List of document URLs to add")
    force_refresh: Optional[bool] = Field(False, description="Force refresh of cached documents")

class URLDocumentResponse(BaseModel):
    url: str
    filename: str
    status: str
    size: Optional[int] = None
    error: Optional[str] = None

class DocumentSourceConfig(BaseModel):
    github_repo: Optional[str] = None
    github_branch: Optional[str] = None
    github_folder: Optional[str] = None

# Initialize FastAPI app
app = FastAPI(
    title="Azure RAG System API",
    description="A powerful Retrieval-Augmented Generation system using Azure OpenAI and MongoDB",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware for web frontend support
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for system components
config: UnifiedRAGConfig = None
workflow: UnifiedRAGWorkflow = None
url_loader: URLDocumentLoader = None
github_manager: GitHubDocumentManager = None
system_initialized: bool = False

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup"""
    global config, workflow, url_loader, github_manager, system_initialized
    
    try:
        logger.info("🚀 Starting Azure RAG System API...")
        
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
        
        # Initialize URL document loader
        url_loader = URLDocumentLoader(config)
        logger.info("✅ URL document loader initialized")
        
        # Initialize GitHub document manager
        github_manager = GitHubDocumentManager(config)
        logger.info("✅ GitHub document manager initialized")
        
        system_initialized = True
        logger.info("🎉 Azure RAG System API is ready!")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize system: {e}")
        system_initialized = False
        raise e

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve a simple web interface"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Azure RAG System</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .container { background: #f5f5f5; padding: 20px; border-radius: 10px; margin: 20px 0; }
            input[type="text"] { width: 100%; padding: 10px; margin: 10px 0; border: 1px solid #ddd; border-radius: 5px; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            button:hover { background: #0056b3; }
            .response { background: white; padding: 15px; border-radius: 5px; margin: 10px 0; border-left: 4px solid #007bff; }
            .loading { color: #666; font-style: italic; }
        </style>
    </head>
    <body>
        <h1>🚀 Azure RAG System</h1>
        <p>Ask questions about your documents and get intelligent AI-powered answers!</p>
        
        <div class="container">
            <h3>Ask a Question</h3>
            <input type="text" id="questionInput" placeholder="What would you like to know about your documents?" />
            <button onclick="askQuestion()">Ask Question</button>
            
            <div id="response"></div>
        </div>
        
        <div class="container">
            <h3>📁 Document Management</h3>
            <div style="margin-bottom: 15px;">
                <h4>Add Documents from URLs</h4>
                <input type="text" id="urlInput" placeholder="Enter document URL (GitHub, Google Drive, Dropbox, etc.)" />
                <button onclick="addUrlDocument()">Add URL Document</button>
                <p style="font-size: 0.9em; color: #666;">
                    📌 Supported: GitHub files, Google Drive public files, Dropbox public files, direct file URLs
                </p>
            </div>
            
            <div style="margin-bottom: 15px;">
                <h4>GitHub Repository Documents</h4>
                <button onclick="loadGitHubDocuments()">Load from GitHub Repository</button>
                <button onclick="listGitHubDocuments()">List Available Documents</button>
            </div>
            
            <div id="documentStatus"></div>
        </div>
        
        <div class="container">
            <h3>API Endpoints</h3>
            <ul>
                <li><a href="/docs">📚 API Documentation (Swagger)</a></li>
                <li><a href="/system/status">🔍 System Status</a></li>
                <li><a href="/documents/list">📁 Local Documents</a></li>
                <li><a href="/documents/github/list">🐙 GitHub Documents</a></li>
                <li><a href="/documents/cache/status">💾 Cache Status</a></li>
                <li><a href="/documents/sources/config">⚙️ Document Sources Config</a></li>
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
                responseDiv.innerHTML = '<div class="loading">🔄 Processing your question...</div>';
                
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
                        responseDiv.innerHTML = `
                            <div class="response">
                                <h4>💬 Answer</h4>
                                <p>${data.response}</p>
                                <hr>
                                <small>
                                    📊 Confidence: ${(data.confidence_score * 100).toFixed(1)}% | 
                                    📚 Sources: ${data.sources_used} | 
                                    ⏱️ Time: ${data.processing_time.toFixed(2)}s
                                </small>
                            </div>
                        `;
                    } else {
                        responseDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Error: ${data.response}</div>`;
                    }
                } catch (error) {
                    responseDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Network error: ${error.message}</div>`;
                }
                
                document.getElementById('questionInput').value = '';
            }
            
            async function addUrlDocument() {
                const url = document.getElementById('urlInput').value;
                if (!url.trim()) {
                    alert('Please enter a URL!');
                    return;
                }
                
                const statusDiv = document.getElementById('documentStatus');
                statusDiv.innerHTML = '<div class="loading">🔄 Adding document from URL...</div>';
                
                try {
                    const response = await fetch('/documents/add-urls', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            urls: [url],
                            force_refresh: false
                        }),
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        const result = data.results[0];
                        if (result.status === 'success') {
                            statusDiv.innerHTML = `
                                <div class="response">
                                    <h4>✅ Document Added Successfully</h4>
                                    <p><strong>File:</strong> ${result.filename}</p>
                                    <p><strong>Size:</strong> ${(result.size / 1024).toFixed(1)} KB</p>
                                    <p><strong>URL:</strong> <a href="${result.url}" target="_blank">${result.url}</a></p>
                                </div>
                            `;
                        } else {
                            statusDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Error: ${result.error}</div>`;
                        }
                    } else {
                        statusDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Error: ${data.detail}</div>`;
                    }
                } catch (error) {
                    statusDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Network error: ${error.message}</div>`;
                }
                
                document.getElementById('urlInput').value = '';
            }
            
            async function loadGitHubDocuments() {
                const statusDiv = document.getElementById('documentStatus');
                statusDiv.innerHTML = '<div class="loading">🔄 Loading documents from GitHub repository...</div>';
                
                try {
                    // First, list available documents
                    const listResponse = await fetch('/documents/github/list');
                    const listData = await listResponse.json();
                    
                    if (listData.documents && listData.documents.length > 0) {
                        const filenames = listData.documents.map(doc => doc.name);
                        
                        // Load the documents
                        const loadResponse = await fetch('/documents/github/load', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json',
                            },
                            body: JSON.stringify(filenames),
                        });
                        
                        const loadData = await loadResponse.json();
                        
                        statusDiv.innerHTML = `
                            <div class="response">
                                <h4>✅ GitHub Documents Loaded</h4>
                                <p><strong>Repository:</strong> ${loadData.repository}</p>
                                <p><strong>Loaded:</strong> ${loadData.loaded_documents}/${filenames.length} documents</p>
                                <ul>
                                    ${loadData.documents.map(doc => 
                                        `<li>${doc.filename} - ${doc.status === 'success' ? '✅' : '❌'}</li>`
                                    ).join('')}
                                </ul>
                            </div>
                        `;
                    } else {
                        statusDiv.innerHTML = '<div class="response" style="border-left-color: #ffc107;">⚠️ No documents found in GitHub repository</div>';
                    }
                } catch (error) {
                    statusDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Error: ${error.message}</div>`;
                }
            }
            
            async function listGitHubDocuments() {
                const statusDiv = document.getElementById('documentStatus');
                statusDiv.innerHTML = '<div class="loading">🔄 Listing GitHub repository documents...</div>';
                
                try {
                    const response = await fetch('/documents/github/list');
                    const data = await response.json();
                    
                    if (data.documents && data.documents.length > 0) {
                        statusDiv.innerHTML = `
                            <div class="response">
                                <h4>📂 Available GitHub Documents</h4>
                                <p><strong>Repository:</strong> <a href="${data.repository_url}" target="_blank">${data.repository}</a></p>
                                <p><strong>Total:</strong> ${data.total_count} documents</p>
                                <ul>
                                    ${data.documents.map(doc => 
                                        `<li>
                                            <strong>${doc.name}</strong> 
                                            (${(doc.size / 1024).toFixed(1)} KB)
                                            <br><small><a href="${doc.url}" target="_blank">View on GitHub</a></small>
                                        </li>`
                                    ).join('')}
                                </ul>
                            </div>
                        `;
                    } else {
                        statusDiv.innerHTML = '<div class="response" style="border-left-color: #ffc107;">⚠️ No documents found in GitHub repository</div>';
                    }
                } catch (error) {
                    statusDiv.innerHTML = `<div class="response" style="border-left-color: #dc3545;">❌ Error: ${error.message}</div>`;
                }
            }
            
            // Allow Enter key to submit question
            document.getElementById('questionInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    askQuestion();
                }
            });
            
            // Allow Enter key to add URL
            document.getElementById('urlInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    addUrlDocument();
                }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question about the documents and get an AI-powered response
    """
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        start_time = time.time()
        logger.info(f"Processing query: {request.question}")
        
        # Process the query using our existing workflow
        result = workflow.process_query(request.question, config.documents_folder)
        
        processing_time = time.time() - start_time
        
        # Format response
        response = QueryResponse(
            status=result['status'],
            response=result['response'],
            confidence_score=result['confidence_score'],
            sources_used=result['sources_used'],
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
    """
    Get the current system status and health checks
    """
    try:
        # Perform quick system checks
        checks = {
            "system_initialized": system_initialized,
            "config_loaded": config is not None,
            "workflow_ready": workflow is not None,
            "mongodb_connected": True,  # You could add actual MongoDB ping here
            "azure_openai_configured": bool(config.azure_openai_api_key if config else False)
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
    """
    List all documents available for querying
    """
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        import os
        from pathlib import Path
        
        documents_folder = Path(config.documents_folder)
        documents = []
        
        if documents_folder.exists():
            for file_path in documents_folder.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.pdf', '.docx', '.csv', '.html', '.htm']:
                    stat = file_path.stat()
                    documents.append(DocumentInfo(
                        filename=file_path.name,
                        size_bytes=stat.st_size,
                        processed=True,  # Could check if actually processed
                        chunks=0,  # Could get actual chunk count from DB
                        timestamp=stat.st_mtime
                    ))
        
        return {"documents": documents, "total_count": len(documents)}
        
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=f"Document listing failed: {str(e)}")

@app.post("/documents/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Upload a new document for processing
    """
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Validate file type
        allowed_extensions = {'.txt', '.pdf', '.docx', '.csv', '.html', '.htm'}
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save file to documents folder
        documents_folder = Path(config.documents_folder)
        documents_folder.mkdir(exist_ok=True)
        
        file_path = documents_folder / file.filename
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(f"Uploaded document: {file.filename}")
        
        return {
            "message": f"Document '{file.filename}' uploaded successfully",
            "filename": file.filename,
            "size_bytes": len(content),
            "path": str(file_path)
        }
        
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=f"Document upload failed: {str(e)}")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return {
        "status": "healthy" if system_initialized else "initializing",
        "timestamp": time.time(),
        "service": "Azure RAG System API"
    }

# URL Document Management Endpoints

@app.post("/documents/add-urls")
async def add_url_documents(request: URLDocumentRequest):
    """Add documents from URLs to the system"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        logger.info(f"Adding {len(request.urls)} documents from URLs")
        
        # Load documents from URLs
        documents = await url_loader.load_documents_from_urls(request.urls, request.force_refresh)
        
        # Process successful documents through the RAG workflow
        successful_docs = [doc for doc in documents if doc["status"] == "success"]
        if successful_docs:
            # Create temporary files for processing
            temp_files = []
            for doc in successful_docs:
                cache_path = doc.get("cached_path")
                if cache_path and Path(cache_path).exists():
                    temp_files.append(cache_path)
            
            if temp_files:
                # Process through workflow (this will generate embeddings)
                sample_query = "What topics are covered in these documents?"
                result = workflow.process_query(sample_query, temp_files)
                logger.info(f"Processed {len(temp_files)} URL documents into RAG system")
        
        # Format response
        responses = []
        for doc in documents:
            responses.append(URLDocumentResponse(
                url=doc["url"],
                filename=doc["filename"],
                status=doc["status"],
                size=doc.get("size"),
                error=doc.get("error")
            ))
        
        success_count = len([r for r in responses if r.status == "success"])
        
        return {
            "message": f"Processed {success_count}/{len(request.urls)} documents successfully",
            "results": responses,
            "total_requested": len(request.urls),
            "successful": success_count,
            "failed": len(request.urls) - success_count
        }
        
    except Exception as e:
        logger.error(f"Error adding URL documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to add URL documents: {str(e)}")

@app.get("/documents/github/list")
async def list_github_documents(repo: Optional[str] = None):
    """List documents available in GitHub repository"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        documents = await github_manager.list_github_documents(repo)
        
        return {
            "repository": repo or github_manager.default_repo,
            "documents": documents,
            "total_count": len(documents),
            "repository_url": f"https://github.com/{repo or github_manager.default_repo}"
        }
        
    except Exception as e:
        logger.error(f"Error listing GitHub documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list GitHub documents: {str(e)}")

@app.post("/documents/github/load")
async def load_github_documents(filenames: List[str], repo: Optional[str] = None, force_refresh: bool = False):
    """Load specific documents from GitHub repository"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Generate GitHub URLs
        urls = github_manager.generate_document_urls(filenames, repo)
        
        # Load documents
        documents = await url_loader.load_documents_from_urls(urls, force_refresh)
        
        # Process successful documents
        successful_docs = [doc for doc in documents if doc["status"] == "success"]
        if successful_docs:
            temp_files = []
            for doc in successful_docs:
                cache_path = doc.get("cached_path")
                if cache_path and Path(cache_path).exists():
                    temp_files.append(cache_path)
            
            if temp_files:
                sample_query = "What topics are covered in these documents?"
                result = workflow.process_query(sample_query, temp_files)
                logger.info(f"Processed {len(temp_files)} GitHub documents into RAG system")
        
        return {
            "repository": repo or github_manager.default_repo,
            "requested_files": filenames,
            "loaded_documents": len(successful_docs),
            "documents": documents
        }
        
    except Exception as e:
        logger.error(f"Error loading GitHub documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load GitHub documents: {str(e)}")

@app.get("/documents/cache/status")
async def get_cache_status():
    """Get status of cached documents"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        cached_docs = url_loader.get_cached_documents()
        
        total_size = sum(doc["size"] for doc in cached_docs)
        valid_count = len([doc for doc in cached_docs if doc["is_valid"]])
        
        return {
            "total_cached": len(cached_docs),
            "valid_cache": valid_count,
            "expired_cache": len(cached_docs) - valid_count,
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / 1024 / 1024, 2),
            "cache_directory": str(url_loader.cache_dir),
            "documents": cached_docs
        }
        
    except Exception as e:
        logger.error(f"Error getting cache status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get cache status: {str(e)}")

@app.delete("/documents/cache/clear")
async def clear_document_cache(older_than_hours: Optional[int] = None):
    """Clear document cache"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        cleared_count = url_loader.clear_cache(older_than_hours)
        
        return {
            "message": f"Cleared {cleared_count} cache files",
            "cleared_count": cleared_count,
            "filter_applied": f"older than {older_than_hours} hours" if older_than_hours else "all files"
        }
        
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")

@app.get("/documents/sources/config")
async def get_document_sources_config():
    """Get current document sources configuration"""
    if not system_initialized:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return {
        "local_documents_folder": config.documents_folder,
        "github_repo": config.github_docs_repo,
        "github_branch": config.github_docs_branch,
        "github_folder": config.github_docs_folder,
        "url_documents_enabled": config.enable_url_documents,
        "cache_duration_hours": config.url_cache_hours,
        "supported_url_sources": [
            "GitHub (github.com, raw.githubusercontent.com)",
            "Google Drive (drive.google.com)",
            "Dropbox (dropbox.com)",
            "Direct file URLs"
        ]
    }

if __name__ == "__main__":
    print("🚀 Starting Azure RAG System API Server...")
    print("📚 Access the web interface at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        reload=False,  # Set to False when running directly
        log_level="info"
    )
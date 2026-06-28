"""
FastAPI application for the RAG system.
Initializes middleware, database connections, services, and registers routers.
"""

import logging
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import Settings
from src.processor import DocumentProcessor
from src.vector_store import VectorStore
from src.storage import AppwriteStorage
from src.routers import auth, documents, query, payments, usage, oauth

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = Settings()
    app = FastAPI(title="RAG System API", version="3.0.0")
    
    # Store settings in app state so dependencies can retrieve them
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    async def startup():
        # Initialize resources and cache on app state
        app.state.vs = VectorStore(settings)
        app.state.processor = DocumentProcessor(settings)
        app.state.storage = AppwriteStorage(settings)
        
        # Ensure daily rate limiting index exists
        app.state.vs._db["rate_limits"].create_index(
            [("user_id", 1), ("date", 1)], unique=True, background=True
        )
        logger.info("Semantic Search memory and Storage backends connected successfully.")

    # Mount modular routers
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(payments.router)
    app.include_router(usage.router)
    app.include_router(oauth.router)

    @app.get("/health", tags=["system"])
    async def health():
        return {
            "status": "healthy",
            "provider": settings.model_provider,
            "timestamp": time.time()
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    print("RAG System API — http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)

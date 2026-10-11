"""
FastAPI application for the RAG system.
Initializes middleware, database connections, services, and registers routers.
"""

import logging
import time
from contextlib import asynccontextmanager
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

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # ── Startup ──
        app.state.vs = VectorStore(settings)
        app.state.processor = DocumentProcessor(settings)
        app.state.storage = AppwriteStorage(settings)

        from src.services.email_service import EmailService
        app.state.email_service = EmailService(settings)

        # Ensure weekly rate limiting index exists
        app.state.vs._db["rate_limits"].create_index(
            [("user_id", 1), ("date", 1)], unique=True, background=True
        )

        # Ensure OTPs have a TTL index to auto-delete expired records
        app.state.vs._db["otps"].create_index(
            "expires_at", expireAfterSeconds=0, background=True
        )
        app.state.vs._db["otps"].create_index("session_id", unique=True, background=True)
        logger.info("Semantic Search memory, Storage, and Email backends connected successfully.")
        yield
        # ── Shutdown ──
        logger.info("Application shutting down.")

    app = FastAPI(title="RAG System API", version="3.0.0", lifespan=lifespan)

    # Store settings in app state so dependencies can retrieve them
    app.state.settings = settings

    # Build allowed origins from settings (restrict instead of wildcard)
    allowed_origins = []
    
    # Add configured frontend_url if present, cleaning trailing slashes
    if settings.frontend_url:
        allowed_origins.append(settings.frontend_url.strip().rstrip("/"))
    
    # Add production URL explicitly
    allowed_origins.append("https://rag-frontend-eyeg.onrender.com")

    # Add local dev origins (both localhost and 127.0.0.1)
    for port in ("3000", "5173", "8080"):
        allowed_origins.append(f"http://localhost:{port}")
        allowed_origins.append(f"http://127.0.0.1:{port}")


    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount modular routers
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(payments.router)
    app.include_router(usage.router)
    app.include_router(oauth.router)

    @app.get("/health", tags=["system"])
    async def health():
        # Check actual MongoDB connectivity
        db_ok = False
        try:
            app.state.vs._client.admin.command("ping")
            db_ok = True
        except Exception:
            pass

        status = "healthy" if db_ok else "degraded"
        return {
            "status": status,
            "provider": settings.chat_provider,
            "embedding_provider": settings.model_provider,
            "database": "connected" if db_ok else "unreachable",
            "storage": "enabled" if app.state.storage.enabled else "disabled",
            "timestamp": time.time(),
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    print("RAG System API — http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)


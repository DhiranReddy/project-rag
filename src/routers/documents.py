"""Document management and ingestion router."""

import logging
import time
import uuid
import tempfile
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from src.config import Settings, SUPPORTED_EXTENSIONS
from src.dependencies import current_user, get_settings, get_vector_store, get_processor, get_storage
from src.models import DeleteResponse, DocumentInfo, IngestResponse
from src.processor import DocumentProcessor
from src.storage import AppwriteStorage
from src.vector_store import VectorStore
from src.services.rate_limiter import check_rate_limit

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)


def ingest_file(path: str, proc: DocumentProcessor, store: VectorStore, owner_id: str, force: bool = False) -> int:
    """Chunk a file, embed, and store. Returns number of chunks created."""
    result = proc.process_document(path)
    if result["status"] != "success":
        raise ValueError(f"Document processing failed: {result.get('error', 'Unknown error')}")
    if not result["chunks"]:
        raise ValueError("No text content could be extracted from the document.")

    filename = result["source_file"]
    file_hash = result["file_hash"]

    if not force and store.is_ingested(filename, file_hash, owner_id=owner_id):
        logger.info("Already ingested: %s", filename)
        return 0

    for chunk in result["chunks"]:
        chunk["owner_id"] = owner_id
        chunk["chunk_id"] = f"{owner_id}_{chunk['chunk_id']}"

    store.delete_document_chunks(filename, owner_id=owner_id)
    store.store_chunks(result["chunks"])
    return len(result["chunks"])


@router.post("/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(current_user),
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
    processor: DocumentProcessor = Depends(get_processor),
    storage_client: AppwriteStorage = Depends(get_storage),
):
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    # Rate limiting check: free users capped at settings.rate_limit_free_uploads
    check_rate_limit(vs._db, user, "uploads", settings.rate_limit_free_uploads)

    # 1. Save locally to a temp path (system /tmp) for processing
    content = await file.read()
    
    # Use system temp directory
    temp_dir = Path(tempfile.gettempdir()) / "rag_uploads" / user["user_id"]
    temp_dir.mkdir(parents=True, exist_ok=True)
    dest = temp_dir / Path(file.filename).name
    dest.write_bytes(content)

    # 2. Upload to Appwrite Storage
    if not storage_client.enabled:
        if dest.exists():
            dest.unlink()
        raise HTTPException(500, "Cloud storage backend is disabled. Please configure Appwrite credentials.")

    appwrite_file_id = None
    try:
        appwrite_file_id = f"file_{uuid.uuid4().hex[:20]}"
        storage_client.upload_file(str(dest), appwrite_file_id)
        # Save metadata record in MongoDB
        vs._db["files"].replace_one(
            {"owner_id": user["user_id"], "filename": file.filename},
            {
                "owner_id": user["user_id"],
                "filename": file.filename,
                "appwrite_file_id": appwrite_file_id,
                "uploaded_at": time.time(),
            },
            upsert=True
        )
    except Exception as e:
        logger.exception("Failed to store file in cloud for user %s: %s", user["user_id"], e)
        # Cleanup temp file and raise
        if dest.exists():
            dest.unlink()
        raise HTTPException(500, "Failed to store file in cloud. The cloud service encountered an issue.")

    # 3. Chunk and ingest
    try:
        chunks = ingest_file(str(dest), processor, vs, owner_id=user["user_id"], force=True)
    except Exception as e:
        logger.exception("Failed to chunk and ingest file '%s' for user %s: %s", file.filename, user["user_id"], e)
        raise HTTPException(500, f"Failed to parse and index document content: {str(e)}")
    finally:
        # Cleanup the temporary upload file
        if dest.exists():
            dest.unlink()

    return IngestResponse(
        status="success",
        message=f"Uploaded and ingested {file.filename}",
        filename=file.filename,
        chunks_created=chunks,
        timestamp=time.time(),
    )


@router.get("/list")
async def list_documents(user: dict = Depends(current_user), vs: VectorStore = Depends(get_vector_store)):
    sources = vs.get_unique_sources(owner_id=user["user_id"])
    all_chunks = vs.get_all_chunks(owner_id=user["user_id"])
    chunk_count = {}
    for c in all_chunks:
        src = c.get("source_file", "")
        chunk_count[src] = chunk_count.get(src, 0) + 1
    docs = [DocumentInfo(filename=s, chunks=chunk_count.get(s, 0)) for s in sources]
    return {"documents": docs, "total": len(docs)}


@router.delete("/{filename}", response_model=DeleteResponse)
async def delete_document(
    filename: str,
    user: dict = Depends(current_user),
    vs: VectorStore = Depends(get_vector_store),
    storage_client: AppwriteStorage = Depends(get_storage),
):
    # Find any metadata mapping to get Appwrite file id
    file_record = vs._db["files"].find_one({"owner_id": user["user_id"], "filename": filename})
    
    try:
        # Delete from vector store chunks
        deleted = vs.delete_document_chunks(filename, owner_id=user["user_id"])
        
        # Delete from Appwrite Storage if mapped
        if file_record and file_record.get("appwrite_file_id"):
            try:
                storage_client.delete_file(file_record["appwrite_file_id"])
            except Exception as e:
                logger.error("Failed to delete file from Appwrite Storage for user %s: %s", user["user_id"], e)
            vs._db["files"].delete_one({"_id": file_record["_id"]})
    except Exception as e:
        logger.exception("Failed to delete document '%s' for user %s: %s", filename, user["user_id"], e)
        raise HTTPException(500, "Failed to delete document from semantic search memory.")
        
    if deleted == 0 and not file_record:
        raise HTTPException(404, f"Document '{filename}' not found")
        
    return DeleteResponse(status="success", message=f"Deleted {filename}", chunks_deleted=deleted)

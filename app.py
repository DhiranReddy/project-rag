"""
FastAPI application for the RAG system.
Provides REST API endpoints for document management and querying.
"""

import logging
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from src.auth import create_token, decode_token, hash_password, verify_password
from src.config import Settings, SUPPORTED_EXTENSIONS
from src.processor import DocumentProcessor
from src.vector_store import VectorStore
from src.storage import AppwriteStorage

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────

class ChatMessageModel(BaseModel):
    role: str
    text: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: List[ChatMessageModel] = Field(default_factory=list)
    top_k: Optional[int] = Field(5, ge=1, le=20)


class QueryResponse(BaseModel):
    status: str
    answer: str
    confidence: float
    sources_used: int
    source_files: List[str]
    chunks_total: int
    processing_time: float


class IngestResponse(BaseModel):
    status: str
    message: str
    filename: str
    chunks_created: int
    timestamp: float


class DocumentInfo(BaseModel):
    filename: str
    chunks: int


class DeleteResponse(BaseModel):
    status: str
    message: str
    chunks_deleted: int


class AuthRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=6, max_length=128)
    name: Optional[str] = Field(None, max_length=80)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class AuthResponse(BaseModel):
    token: str
    user: dict


class UpdateProfileRequest(BaseModel):
    name: Optional[str] = Field(None, max_length=80)
    current_password: Optional[str] = Field(None, min_length=6, max_length=128)
    new_password: Optional[str] = Field(None, min_length=6, max_length=128)


# ── Application factory ────────────────────────────────────

def create_app() -> FastAPI:
    settings = Settings()
    processor = DocumentProcessor(settings)
    storage_client = AppwriteStorage(settings)

    app = FastAPI(title="RAG System API", version="2.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    # Lazy-init vector store (connects to MongoDB at startup)
    vs: VectorStore = None

    @app.on_event("startup")
    async def startup():
        nonlocal vs
        vs = VectorStore(settings)
        logger.info("Vector store connected")
        logger.info("Startup folder ingestion skipped because documents are user-specific")

    def _ingest_file(path: str, proc: DocumentProcessor, store: VectorStore, owner_id: str, force: bool = False) -> int:
        """Chunk a file, embed, and store. Returns number of chunks created."""
        result = proc.process_document(path)
        if result["status"] != "success" or not result["chunks"]:
            return 0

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

    def _clean_user(user: dict) -> dict:
        return {
            "user_id": user["user_id"],
            "email": user["email"],
            "name": user.get("name", ""),
            "created_at": user.get("created_at", 0),
        }

    def _token_for(user: dict) -> str:
        return create_token(
            {"sub": user["user_id"], "email": user["email"]},
            settings.auth_secret_key,
            settings.auth_token_hours * 3600,
        )

    async def current_user(authorization: Optional[str] = Header(None)) -> dict:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Login required")

        token = authorization.removeprefix("Bearer ").strip()
        try:
            payload = decode_token(token, settings.auth_secret_key)
        except ValueError as exc:
            raise HTTPException(401, str(exc)) from exc

        user = vs._db["users"].find_one({"user_id": payload.get("sub")}, {"_id": 0, "password_hash": 0})
        if not user:
            raise HTTPException(401, "User not found")
        return user

    # ── Routes ──────────────────────────────────────────────

    @app.get("/health")
    async def health():
        return {"status": "healthy", "provider": settings.model_provider, "timestamp": time.time()}

    @app.post("/auth/signup", response_model=AuthResponse)
    async def signup(req: AuthRequest):
        email = req.email.strip().lower()
        if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
            raise HTTPException(400, "Enter a valid email address")

        user = {
            "user_id": uuid.uuid4().hex,
            "email": email,
            "name": (req.name or email.split("@", 1)[0]).strip(),
            "password_hash": hash_password(req.password),
            "created_at": time.time(),
        }
        try:
            vs._db["users"].insert_one(user)
        except DuplicateKeyError as exc:
            raise HTTPException(409, "An account with this email already exists") from exc

        return AuthResponse(token=_token_for(user), user=_clean_user(user))

    @app.post("/auth/login", response_model=AuthResponse)
    async def login(req: LoginRequest):
        email = req.email.strip().lower()
        user = vs._db["users"].find_one({"email": email}, {"_id": 0})
        if not user or not verify_password(req.password, user.get("password_hash", "")):
            raise HTTPException(401, "Invalid email or password")

        return AuthResponse(token=_token_for(user), user=_clean_user(user))

    @app.get("/auth/me")
    async def me(user: dict = Depends(current_user)):
        return {"user": user}

    @app.post("/auth/update")
    async def update_profile(req: UpdateProfileRequest, user: dict = Depends(current_user)):
        update_data = {}
        if req.name is not None:
            new_name = req.name.strip()
            if not new_name:
                raise HTTPException(400, "Name cannot be empty")
            update_data["name"] = new_name
            
        if req.new_password:
            if not req.current_password:
                raise HTTPException(400, "Current password is required to change password")
            db_user = vs._db["users"].find_one({"user_id": user["user_id"]})
            if not db_user or not verify_password(req.current_password, db_user.get("password_hash", "")):
                raise HTTPException(400, "Incorrect current password")
            update_data["password_hash"] = hash_password(req.new_password)
            
        if not update_data:
            return {"status": "success", "message": "No changes requested", "user": _clean_user(user)}
            
        vs._db["users"].update_one({"user_id": user["user_id"]}, {"$set": update_data})
        updated_user = vs._db["users"].find_one({"user_id": user["user_id"]}, {"_id": 0, "password_hash": 0})
        return {"status": "success", "message": "Profile updated successfully", "user": _clean_user(updated_user)}

    @app.post("/documents/upload", response_model=IngestResponse)
    async def upload_document(file: UploadFile = File(...), user: dict = Depends(current_user)):
        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported format. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

        # 1. Save locally to a temp path (system /tmp) for processing
        import tempfile
        content = await file.read()
        
        # Use system temp directory which is guaranteed to be writable by non-root users
        temp_dir = Path(tempfile.gettempdir()) / "rag_uploads" / user["user_id"]
        temp_dir.mkdir(parents=True, exist_ok=True)
        dest = temp_dir / Path(file.filename).name
        dest.write_bytes(content)

        # 2. Upload to Appwrite Storage (required)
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
            # Cleanup temp file and raise
            if dest.exists():
                dest.unlink()
            raise HTTPException(500, f"Failed to store file in cloud: {e}")

        # 3. Chunk and ingest
        try:
            chunks = _ingest_file(str(dest), processor, vs, owner_id=user["user_id"], force=True)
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

    @app.get("/documents/list")
    async def list_documents(user: dict = Depends(current_user)):
        sources = vs.get_unique_sources(owner_id=user["user_id"])
        all_chunks = vs.get_all_chunks(owner_id=user["user_id"])
        chunk_count = {}
        for c in all_chunks:
            src = c.get("source_file", "")
            chunk_count[src] = chunk_count.get(src, 0) + 1
        docs = [DocumentInfo(filename=s, chunks=chunk_count.get(s, 0)) for s in sources]
        return {"documents": docs, "total": len(docs)}

    @app.delete("/documents/{filename}", response_model=DeleteResponse)
    async def delete_document(filename: str, user: dict = Depends(current_user)):
        # Find any metadata mapping to get Appwrite file id
        file_record = vs._db["files"].find_one({"owner_id": user["user_id"], "filename": filename})
        
        # Delete from vector store chunks
        deleted = vs.delete_document_chunks(filename, owner_id=user["user_id"])
        
        # Delete from Appwrite Storage if mapped
        if file_record and file_record.get("appwrite_file_id"):
            storage_client.delete_file(file_record["appwrite_file_id"])
            vs._db["files"].delete_one({"_id": file_record["_id"]})
            
        if deleted == 0 and not file_record:
            raise HTTPException(404, f"Document '{filename}' not found")
            
        return DeleteResponse(status="success", message=f"Deleted {filename}", chunks_deleted=deleted)

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest, user: dict = Depends(current_user)):
        start = time.time()

        results = vs.search(req.question, top_k=req.top_k, owner_id=user["user_id"])
        context_parts = [f"[Source {i+1}: {r['source_file']}]\n{r['text']}" for i, r in enumerate(results)]
        context = "\n\n".join(context_parts)

        # Generate answer using LLM
        if results and context:
            answer = _generate_answer(req.question, context, req.history, settings)
            confidence = sum(r["similarity_score"] for r in results) / len(results)
        else:
            answer = f"No relevant documents found for: '{req.question}'"
            confidence = 0.0

        source_files = list({r["source_file"] for r in results if r.get("source_file")})
        chunks_total = len(vs.get_all_chunks(owner_id=user["user_id"]))

        return QueryResponse(
            status="success",
            answer=answer,
            confidence=round(confidence, 4),
            sources_used=len(results),
            source_files=source_files,
            chunks_total=chunks_total,
            processing_time=round(time.time() - start, 3),
        )

    return app


def _generate_answer(question: str, context: str, history: List[ChatMessageModel], settings: Settings) -> str:
    """Generate an answer using the configured LLM."""
    if settings.demo_mode:
        return f"[DEMO MODE] Based on {len(context)} chars of context, here is the answer about: {question}"

    system_prompt = (
        "You are a detailed and comprehensive RAG assistant. Provide thorough, well-structured, and complete answers "
        "based strictly on the provided document context. Elaborate on key terms, list relevant facts, and provide context "
        "where possible using bullet points or paragraphs. Do not use external general knowledge. "
        "If the context is insufficient, state that clearly."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    try:
        if settings.model_provider == "azure":
            from langchain_openai import AzureChatOpenAI
            from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

            llm = AzureChatOpenAI(
                azure_endpoint=settings.azure_openai_endpoint,
                api_key=settings.azure_openai_api_key,
                api_version=settings.azure_openai_api_version,
                azure_deployment=settings.chat_deployment,
                temperature=settings.model_temperature,
            )
            lc_messages = []
            lc_messages.append(SystemMessage(content=system_prompt))
            for h in history[-6:]:
                role = h.role.strip().lower()
                if role == "assistant":
                    lc_messages.append(AIMessage(content=h.text))
                else:
                    lc_messages.append(HumanMessage(content=h.text))
            lc_messages.append(HumanMessage(content=user_prompt))
            resp = llm.invoke(lc_messages)
            return resp.content
        else:
            return _generate_huggingface_answer(system_prompt, user_prompt, history, settings)
    except Exception as e:
        error = f"{type(e).__name__}: {e!s}" if str(e) else type(e).__name__
        logger.exception("LLM generation failed: %s", error)
        return f"Error generating response: {error}"


def _generate_huggingface_answer(system_prompt: str, user_prompt: str, history: List[ChatMessageModel], settings: Settings) -> str:
    """Generate with Hugging Face chat or text-generation models."""
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=settings.huggingface_api_token, timeout=60)
    model = settings.huggingface_chat_model
    task = settings.huggingface_task

    if task in {"chat-completion", "conversational", "chat"}:
        hf_messages = []
        hf_messages.append({"role": "system", "content": system_prompt})
        for h in history[-6:]:
            role = "assistant" if h.role.strip().lower() == "assistant" else "user"
            hf_messages.append({"role": role, "content": h.text})
        hf_messages.append({"role": "user", "content": user_prompt})

        resp = client.chat_completion(
            model=model,
            messages=hf_messages,
            max_tokens=1024,
            temperature=settings.model_temperature,
        )
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"Hugging Face model '{model}' returned an empty response")
        return content.strip()

    history_str = ""
    for h in history[-6:]:
        prefix = "User" if h.role.strip().lower() == "user" else "Assistant"
        history_str += f"{prefix}: {h.text}\n\n"

    prompt = (
        f"{system_prompt}\n\n"
        f"Conversation History:\n{history_str}"
        f"{user_prompt}\n\n"
        "Answer:"
    )
    try:
        resp = client.text_generation(
            prompt,
            model=model,
            max_new_tokens=512,
            temperature=settings.model_temperature,
            return_full_text=False,
        )
    except StopIteration as exc:
        raise ValueError(
            f"Hugging Face model '{model}' is not available for text-generation through Inference Providers. "
            "Use a chat-completion model such as 'openai/gpt-oss-20b:fastest', or choose a text-generation "
            "model with an active provider mapping."
        ) from exc
    return _huggingface_text(resp)


def _huggingface_text(response: Any) -> str:
    """Extract text from the shapes returned by huggingface_hub versions/providers."""
    if isinstance(response, str):
        return response.strip()

    generated_text = getattr(response, "generated_text", None)
    if generated_text:
        return str(generated_text).strip()

    if isinstance(response, list) and response:
        first = response[0]
        if isinstance(first, dict):
            return str(first.get("generated_text", "")).strip()
        generated_text = getattr(first, "generated_text", None)
        if generated_text:
            return str(generated_text).strip()

    return str(response).strip()


# ── Entry point ─────────────────────────────────────────────

app = create_app()

if __name__ == "__main__":
    import uvicorn

    print("RAG System API — http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)

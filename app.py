"""
FastAPI application for the RAG system.
Provides REST API endpoints for document management and querying.
"""

import logging
import time
from pathlib import Path
from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import Settings, SUPPORTED_EXTENSIONS
from src.processor import DocumentProcessor
from src.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Pydantic models ────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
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


# ── Application factory ────────────────────────────────────

def create_app() -> FastAPI:
    settings = Settings()
    processor = DocumentProcessor(settings)

    app = FastAPI(title="RAG System API", version="2.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    # Lazy-init vector store (connects to MongoDB at startup)
    vs: VectorStore = None

    @app.on_event("startup")
    async def startup():
        nonlocal vs
        vs = VectorStore(settings)
        logger.info("Vector store connected")

        # Ingest documents from folder if it exists and has files
        docs = processor.discover_documents(settings.documents_folder)
        if docs:
            logger.info("Found %d documents in %s, ingesting...", len(docs), settings.documents_folder)
            for path in docs:
                _ingest_file(path, processor, vs, force=False)
            logger.info("Startup ingestion complete")
        else:
            logger.info("No documents found in %s — skipping startup ingestion", settings.documents_folder)

    def _ingest_file(path: str, proc: DocumentProcessor, store: VectorStore, force: bool = False) -> int:
        """Chunk a file, embed, and store. Returns number of chunks created."""
        result = proc.process_document(path)
        if result["status"] != "success" or not result["chunks"]:
            return 0

        filename = result["source_file"]
        file_hash = result["file_hash"]

        if not force and store.is_ingested(filename, file_hash):
            logger.info("Already ingested: %s", filename)
            return 0

        store.delete_document_chunks(filename)
        store.store_chunks(result["chunks"])
        return len(result["chunks"])

    # ── Routes ──────────────────────────────────────────────

    @app.get("/health")
    async def health():
        return {"status": "healthy", "provider": settings.model_provider, "timestamp": time.time()}

    @app.post("/documents/upload", response_model=IngestResponse)
    async def upload_document(file: UploadFile = File(...)):
        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported format. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

        content = await file.read()
        dest = Path(settings.documents_folder) / file.filename
        dest.write_bytes(content)

        chunks = _ingest_file(str(dest), processor, vs, force=True)
        return IngestResponse(
            status="success",
            message=f"Uploaded and ingested {file.filename}",
            filename=file.filename,
            chunks_created=chunks,
            timestamp=time.time(),
        )

    @app.get("/documents/list")
    async def list_documents():
        sources = vs.get_unique_sources()
        all_chunks = vs.get_all_chunks()
        chunk_count = {}
        for c in all_chunks:
            src = c.get("source_file", "")
            chunk_count[src] = chunk_count.get(src, 0) + 1
        docs = [DocumentInfo(filename=s, chunks=chunk_count.get(s, 0)) for s in sources]
        return {"documents": docs, "total": len(docs)}

    @app.delete("/documents/{filename}", response_model=DeleteResponse)
    async def delete_document(filename: str):
        deleted = vs.delete_document_chunks(filename)
        if deleted == 0:
            raise HTTPException(404, f"Document '{filename}' not found")
        # Remove from disk if present
        local = Path(settings.documents_folder) / filename
        if local.exists():
            local.unlink()
        return DeleteResponse(status="success", message=f"Deleted {filename}", chunks_deleted=deleted)

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest):
        start = time.time()

        results = vs.search(req.question, top_k=req.top_k)
        context_parts = [f"[Source {i+1}: {r['source_file']}]\n{r['text']}" for i, r in enumerate(results)]
        context = "\n\n".join(context_parts)

        # Generate answer using LLM
        if results and context:
            answer = _generate_answer(req.question, context, settings)
            confidence = sum(r["similarity_score"] for r in results) / len(results)
        else:
            answer = f"No relevant documents found for: '{req.question}'"
            confidence = 0.0

        source_files = list({r["source_file"] for r in results if r.get("source_file")})
        chunks_total = len(vs.get_all_chunks())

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


def _generate_answer(question: str, context: str, settings: Settings) -> str:
    """Generate an answer using the configured LLM."""
    if settings.demo_mode:
        return f"[DEMO MODE] Based on {len(context)} chars of context, here is the answer about: {question}"

    system_prompt = (
        "You are a RAG assistant. Answer ONLY based on the provided document context. "
        "Do not use general knowledge. If the context is insufficient, say so."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    try:
        if settings.model_provider == "azure":
            from langchain_openai import AzureChatOpenAI
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = AzureChatOpenAI(
                azure_endpoint=settings.azure_openai_endpoint,
                api_key=settings.azure_openai_api_key,
                api_version=settings.azure_openai_api_version,
                azure_deployment=settings.chat_deployment,
                temperature=settings.model_temperature,
            )
            resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
            return resp.content
        else:
            return _generate_huggingface_answer(system_prompt, user_prompt, settings)
    except Exception as e:
        error = f"{type(e).__name__}: {e!s}" if str(e) else type(e).__name__
        logger.exception("LLM generation failed: %s", error)
        return f"Error generating response: {error}"


def _generate_huggingface_answer(system_prompt: str, user_prompt: str, settings: Settings) -> str:
    """Generate with Hugging Face chat or text-generation models."""
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=settings.huggingface_api_token, timeout=60)
    model = settings.huggingface_chat_model
    task = settings.huggingface_task

    if task in {"chat-completion", "conversational", "chat"}:
        resp = client.chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
            temperature=settings.model_temperature,
        )
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"Hugging Face model '{model}' returned an empty response")
        return content.strip()

    prompt = (
        f"{system_prompt}\n\n"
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

"""Query API router for running document retrieval and answer generation."""

import time
from fastapi import APIRouter, Depends, HTTPException

from src.config import Settings
from src.dependencies import current_user, get_settings, get_vector_store
from src.models import QueryRequest, QueryResponse
from src.vector_store import VectorStore
from src.services.llm_service import detect_prompt_injection, generate_answer
from src.services.rate_limiter import check_rate_limit

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query(
    req: QueryRequest,
    user: dict = Depends(current_user),
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    start = time.time()

    if detect_prompt_injection(req.question):
        raise HTTPException(
            status_code=400,
            detail="Potential security violation: Prompt injection or system override pattern detected."
        )

    # Rate limiting: free users capped at N queries/day
    check_rate_limit(vs._db, user, "queries", settings.rate_limit_free_queries)

    results = vs.search(req.question, top_k=req.top_k, owner_id=user["user_id"])
    context_parts = [f"[Source {i+1}: {r['source_file']}]\n{r['text']}" for i, r in enumerate(results)]
    context = "\n\n".join(context_parts)

    # Generate answer using LLM
    if results and context:
        answer = generate_answer(req.question, context, req.history, settings)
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

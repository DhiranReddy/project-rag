"""Usage stats and weekly quotas router."""

from fastapi import APIRouter, Depends
from src.config import Settings
from src.dependencies import current_user, get_settings, get_vector_store
from src.vector_store import VectorStore
from src.services.rate_limiter import current_week_utc, next_reset_utc

router = APIRouter(prefix="/usage", tags=["usage"])


@router.get("")
async def get_usage(
    user: dict = Depends(current_user),
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    """Return weekly usage counts and limits for the current user."""
    week_start = current_week_utc()
    doc = vs._db["rate_limits"].find_one({"user_id": user["user_id"], "date": week_start}) or {}
    is_pro = user.get("is_pro", False)
    return {
        "is_pro": is_pro,
        "uploads_used": doc.get("uploads", 0),
        "uploads_limit": None if is_pro else settings.rate_limit_free_uploads,
        "queries_used": doc.get("queries", 0),
        "queries_limit": None if is_pro else settings.rate_limit_free_queries,
        "reset_date": next_reset_utc(),
    }

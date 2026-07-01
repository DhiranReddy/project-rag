"""Shared API dependencies for FastAPI endpoints."""

from typing import Optional
from fastapi import Depends, Header, HTTPException, Request
from src.auth import decode_token
from src.config import Settings
from src.vector_store import VectorStore
from src.processor import DocumentProcessor
from src.storage import AppwriteStorage


def get_settings(request: Request) -> Settings:
    """Retrieve app Settings from application state."""
    return request.app.state.settings


def get_vector_store(request: Request) -> VectorStore:
    """Retrieve shared VectorStore from application state."""
    return request.app.state.vs


def get_processor(request: Request) -> DocumentProcessor:
    """Retrieve shared DocumentProcessor from application state."""
    return request.app.state.processor


def get_storage(request: Request) -> AppwriteStorage:
    """Retrieve shared AppwriteStorage from application state."""
    return request.app.state.storage


def get_email_service(request: Request):
    """Retrieve shared EmailService from application state."""
    return request.app.state.email_service


async def current_user(
    authorization: Optional[str] = Header(None),
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
) -> dict:
    """Validate bearer token and return the authenticated user."""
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

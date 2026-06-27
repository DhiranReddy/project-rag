"""Authentication endpoints router."""

import time
import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pymongo.errors import DuplicateKeyError
from src.auth import create_token, hash_password, verify_password
from src.config import Settings
from src.dependencies import current_user, get_settings, get_vector_store
from src.models import AuthRequest, AuthResponse, LoginRequest, UpdateProfileRequest
from src.vector_store import VectorStore

router = APIRouter(prefix="/auth", tags=["auth"])


def clean_user(user: dict) -> dict:
    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "name": user.get("name", ""),
        "created_at": user.get("created_at", 0),
        "is_pro": user.get("is_pro", False),
    }


def token_for(user: dict, settings: Settings) -> str:
    return create_token(
        {"sub": user["user_id"], "email": user["email"]},
        settings.auth_secret_key,
        settings.auth_token_hours * 3600,
    )


@router.post("/signup", response_model=AuthResponse)
async def signup(req: AuthRequest, settings: Settings = Depends(get_settings), vs: VectorStore = Depends(get_vector_store)):
    email = req.email.strip().lower()
    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise HTTPException(400, "Enter a valid email address")

    user = {
        "user_id": uuid.uuid4().hex,
        "email": email,
        "name": (req.name or email.split("@", 1)[0]).strip(),
        "password_hash": hash_password(req.password),
        "created_at": time.time(),
        "is_pro": False,
    }
    try:
        vs._db["users"].insert_one(user)
    except DuplicateKeyError as exc:
        raise HTTPException(409, "An account with this email already exists") from exc

    return AuthResponse(token=token_for(user, settings), user=clean_user(user))


@router.post("/login", response_model=AuthResponse)
async def login(req: LoginRequest, settings: Settings = Depends(get_settings), vs: VectorStore = Depends(get_vector_store)):
    email = req.email.strip().lower()
    user = vs._db["users"].find_one({"email": email}, {"_id": 0})
    if not user or not verify_password(req.password, user.get("password_hash", "")):
        raise HTTPException(401, "Invalid email or password")

    return AuthResponse(token=token_for(user, settings), user=clean_user(user))


@router.get("/me")
async def me(user: dict = Depends(current_user)):
    return {"user": clean_user(user)}


@router.post("/update")
async def update_profile(
    req: UpdateProfileRequest,
    user: dict = Depends(current_user),
    vs: VectorStore = Depends(get_vector_store),
):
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
        return {"status": "success", "message": "No changes requested", "user": clean_user(user)}
        
    vs._db["users"].update_one({"user_id": user["user_id"]}, {"$set": update_data})
    updated_user = vs._db["users"].find_one({"user_id": user["user_id"]}, {"_id": 0, "password_hash": 0})
    return {"status": "success", "message": "Profile updated successfully", "user": clean_user(updated_user)}

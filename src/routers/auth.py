"""Authentication endpoints router."""

import time
import uuid
import secrets
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pymongo.errors import DuplicateKeyError

from src.auth import create_token, hash_password, verify_password
from src.config import Settings
from src.dependencies import current_user, get_settings, get_vector_store, get_email_service
from src.models import AuthRequest, LoginRequest, UpdateProfileRequest, VerifyOtpRequest, ResendOtpRequest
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



def generate_6digit_otp() -> str:
    return "".join(str(secrets.randbelow(10)) for _ in range(6))


@router.post("/signup")
async def signup(
    req: AuthRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
    email_service=Depends(get_email_service),
):
    email = req.email.strip().lower()
    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise HTTPException(400, "Enter a valid email address")

    # Check duplicate email early
    existing_user = vs._db["users"].find_one({"email": email})
    if existing_user:
        raise HTTPException(409, "An account with this email already exists")

    # Generate OTP and session details
    session_id = secrets.token_hex(16)
    otp_code = generate_6digit_otp()
    otp_hash = hash_password(otp_code) # reuse password hashing for safety
    expiry = time.time() + (settings.otp_expiry_minutes * 60)

    # Save temporary registration details in otps collection
    temp_user_data = {
        "email": email,
        "name": (req.name or email.split("@", 1)[0]).strip(),
        "password_hash": hash_password(req.password),
    }

    vs._db["otps"].insert_one({
        "session_id": session_id,
        "email": email,
        "otp_hash": otp_hash,
        "action": "signup",
        "temp_user_data": temp_user_data,
        "expires_at": expiry,
        "verified": False,
        "last_sent_at": time.time()
    })

    # Dispatch email in background thread
    background_tasks.add_task(
        email_service.send_otp_email,
        recipient_email=email,
        otp_code=otp_code,
        action="signup"
    )

    return {
        "status": "otp_pending",
        "session_id": session_id,
        "action": "signup",
        "message": f"Verification code has been sent to {email}"
    }


@router.post("/login")
async def login(
    req: LoginRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
    email_service=Depends(get_email_service),
):
    email = req.email.strip().lower()
    user = vs._db["users"].find_one({"email": email}, {"_id": 0})
    if not user or not verify_password(req.password, user.get("password_hash", "")):
        raise HTTPException(401, "Invalid email or password")

    # Generate OTP and session details
    session_id = secrets.token_hex(16)
    otp_code = generate_6digit_otp()
    otp_hash = hash_password(otp_code)
    expiry = time.time() + (settings.otp_expiry_minutes * 60)

    vs._db["otps"].insert_one({
        "session_id": session_id,
        "email": email,
        "otp_hash": otp_hash,
        "action": "login",
        "expires_at": expiry,
        "verified": False,
        "last_sent_at": time.time()
    })

    # Dispatch email in background thread
    background_tasks.add_task(
        email_service.send_otp_email,
        recipient_email=email,
        otp_code=otp_code,
        action="login"
    )

    return {
        "status": "otp_pending",
        "session_id": session_id,
        "action": "login",
        "message": f"Verification code has been sent to {email}"
    }


@router.post("/verify-otp")
async def verify_otp(
    req: VerifyOtpRequest,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    # Retrieve OTP record
    otp_record = vs._db["otps"].find_one({"session_id": req.session_id})
    if not otp_record:
        raise HTTPException(400, "Invalid or expired verification session")

    if time.time() > otp_record["expires_at"]:
        vs._db["otps"].delete_one({"session_id": req.session_id})
        raise HTTPException(400, "Verification code has expired")

    if not verify_password(req.code, otp_record["otp_hash"]):
        raise HTTPException(400, "Incorrect verification code")

    # Mark as verified and process final action
    vs._db["otps"].delete_one({"session_id": req.session_id}) # remove to avoid double reuse

    email = otp_record["email"]

    if otp_record["action"] == "signup":
        temp_data = otp_record.get("temp_user_data", {})
        user = {
            "user_id": uuid.uuid4().hex,
            "email": email,
            "name": temp_data.get("name", email.split("@", 1)[0]),
            "password_hash": temp_data.get("password_hash"),
            "created_at": time.time(),
            "is_pro": False,
        }
        try:
            vs._db["users"].insert_one(user)
        except DuplicateKeyError as exc:
            raise HTTPException(409, "An account with this email already exists") from exc
    else:
        # Login action
        user = vs._db["users"].find_one({"email": email}, {"_id": 0})
        if not user:
            raise HTTPException(404, "User account not found")

    return {
        "token": token_for(user, settings),
        "user": clean_user(user)
    }


@router.post("/resend-otp")
async def resend_otp(
    req: ResendOtpRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
    email_service=Depends(get_email_service),
):
    otp_record = vs._db["otps"].find_one({"session_id": req.session_id})
    if not otp_record:
        raise HTTPException(400, "Invalid or expired verification session")

    # Rate limiting check: resend allowed every 60 seconds
    COOLDOWN_SECONDS = 60
    time_since_last = time.time() - otp_record.get("last_sent_at", 0)
    if time_since_last < COOLDOWN_SECONDS:
        wait_time = int(COOLDOWN_SECONDS - time_since_last)
        raise HTTPException(429, f"Please wait {wait_time} seconds before requesting a new code.")

    # Generate new OTP code
    otp_code = generate_6digit_otp()
    otp_hash = hash_password(otp_code)
    new_expiry = time.time() + (settings.otp_expiry_minutes * 60)

    # Update OTP session record
    vs._db["otps"].update_one(
        {"session_id": req.session_id},
        {"$set": {
            "otp_hash": otp_hash,
            "expires_at": new_expiry,
            "last_sent_at": time.time()
        }}
    )

    # Send new code in background
    background_tasks.add_task(
        email_service.send_otp_email,
        recipient_email=otp_record["email"],
        otp_code=otp_code,
        action=otp_record["action"]
    )

    return {
        "status": "success",
        "message": f"A new verification code has been sent to {otp_record['email']}"
    }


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

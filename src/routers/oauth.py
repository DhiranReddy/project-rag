"""OAuth routers utilizing Auth0 as identity broker."""

import time
import urllib.parse
import uuid
import requests
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from src.config import Settings
from src.dependencies import get_settings, get_vector_store
from src.routers.auth import token_for
from src.vector_store import VectorStore

router = APIRouter(prefix="/auth/oauth", tags=["oauth"])


def normalize_domain(domain: str) -> str:
    """Ensure the domain has a scheme."""
    domain = domain.strip()
    if not domain.startswith("http://") and not domain.startswith("https://"):
        return f"https://{domain}"
    return domain


@router.get("/login")
async def oauth_login(settings: Settings = Depends(get_settings)):
    """Redirect user to Auth0 Universal Login page."""
    if not settings.auth0_domain or not settings.auth0_client_id:
        raise HTTPException(status_code=400, detail="Auth0 is not configured on the server")

    domain = normalize_domain(settings.auth0_domain)
    redirect_uri = f"{settings.backend_url}/auth/oauth/auth0/callback"

    params = {
        "client_id": settings.auth0_client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid profile email",
    }
    
    auth_url = f"{domain}/authorize?{urllib.parse.urlencode(params)}"
    return RedirectResponse(auth_url)


@router.get("/auth0/callback")
async def oauth_callback(
    code: str,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    """Receive code from Auth0, fetch user profile, and issue local session token."""
    if not settings.auth0_domain or not settings.auth0_client_id or not settings.auth0_client_secret:
        raise HTTPException(status_code=400, detail="Auth0 is not fully configured on the server")

    domain = normalize_domain(settings.auth0_domain)
    redirect_uri = f"{settings.backend_url}/auth/oauth/auth0/callback"

    # 1. Exchange code for access token
    token_url = f"{domain}/oauth/token"
    token_data = {
        "grant_type": "authorization_code",
        "client_id": settings.auth0_client_id,
        "client_secret": settings.auth0_client_secret,
        "code": code,
        "redirect_uri": redirect_uri,
    }
    
    try:
        res = requests.post(token_url, json=token_data, timeout=10)
        res.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to retrieve token from Auth0: {str(exc)}"
        ) from exc

    tokens = res.json()
    access_token = tokens.get("access_token")
    if not access_token:
        raise HTTPException(status_code=400, detail="Auth0 response did not include access_token")

    # 2. Fetch user information
    userinfo_url = f"{domain}/userinfo"
    try:
        user_res = requests.get(
            userinfo_url,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=10
        )
        user_res.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to retrieve user profile from Auth0: {str(exc)}"
        ) from exc

    user_info = user_res.json()
    email = user_info.get("email")
    if not email:
        raise HTTPException(status_code=400, detail="Auth0 profile does not contain a verified email address")

    email = email.strip().lower()
    name = user_info.get("name") or user_info.get("nickname") or email.split("@")[0]

    # 3. Lookup user in DB or provision a new one
    user = vs._db["users"].find_one({"email": email}, {"_id": 0})
    if not user:
        # Create brand new user
        user = {
            "user_id": uuid.uuid4().hex,
            "email": email,
            "name": name,
            "password_hash": "",  # Empty hash prevents local password authentication
            "created_at": time.time(),
            "is_pro": False,
            "oauth_providers": ["auth0"],
        }
        vs._db["users"].insert_one(user)
    else:
        # User exists, link provider tracking if not set
        oauth_providers = user.get("oauth_providers", [])
        if "auth0" not in oauth_providers:
            oauth_providers.append("auth0")
            vs._db["users"].update_one(
                {"user_id": user["user_id"]},
                {"$set": {"oauth_providers": oauth_providers}}
            )
            user["oauth_providers"] = oauth_providers

    # 4. Generate local JWT token
    local_token = token_for(user, settings)

    # 5. Redirect back to frontend callback handler
    encoded_name = urllib.parse.quote(name)
    frontend_redirect_url = (
        f"{settings.frontend_url}/login/callback"
        f"?token={local_token}"
        f"&user_id={user['user_id']}"
        f"&email={email}"
        f"&name={encoded_name}"
    )
    return RedirectResponse(frontend_redirect_url)


class TokenExchangeRequest(BaseModel):
    accessToken: str


@router.post("/exchange")
async def oauth_exchange(
    req: TokenExchangeRequest,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    """Verify Auth0 access token directly via Auth0 /userinfo endpoint, and issue local JWT."""
    if not settings.auth0_domain:
        raise HTTPException(status_code=400, detail="Auth0 domain is not configured on the server")

    domain = normalize_domain(settings.auth0_domain)

    # 1. Fetch user information from Auth0 using the provided access token
    userinfo_url = f"{domain}/userinfo"
    try:
        user_res = requests.get(
            userinfo_url,
            headers={"Authorization": f"Bearer {req.accessToken}"},
            timeout=10
        )
        user_res.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=401,
            detail=f"Invalid Auth0 access token: {str(exc)}"
        ) from exc

    user_info = user_res.json()
    email = user_info.get("email")
    if not email:
        raise HTTPException(status_code=400, detail="Auth0 profile does not contain a verified email address")

    email = email.strip().lower()
    name = user_info.get("name") or user_info.get("nickname") or email.split("@")[0]

    # 2. Lookup or provision user
    user = vs._db["users"].find_one({"email": email}, {"_id": 0})
    if not user:
        user = {
            "user_id": uuid.uuid4().hex,
            "email": email,
            "name": name,
            "password_hash": "",
            "created_at": time.time(),
            "is_pro": False,
            "oauth_providers": ["auth0"],
        }
        vs._db["users"].insert_one(user)
    else:
        oauth_providers = user.get("oauth_providers", [])
        if "auth0" not in oauth_providers:
            oauth_providers.append("auth0")
            vs._db["users"].update_one(
                {"user_id": user["user_id"]},
                {"$set": {"oauth_providers": oauth_providers}}
            )
            user["oauth_providers"] = oauth_providers

    # 3. Generate our local JWT token
    local_token = token_for(user, settings)
    
    return {
        "token": local_token,
        "user": {
            "user_id": user["user_id"],
            "email": email,
            "name": name,
            "created_at": user.get("created_at", time.time())
        }
    }


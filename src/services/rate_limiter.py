"""Daily rate limit controller for Free tier users."""

from datetime import datetime, timezone
from fastapi import HTTPException


def today_utc() -> str:
    """Return today's date string in UTC (used as the daily window key)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def check_rate_limit(db, user: dict, action: str, limit: int) -> None:
    """Raise HTTP 429 if user has exceeded their daily action quota, else increment."""
    if user.get("is_pro"):
        return  # Pro users are unlimited

    user_id = user["user_id"]
    today = today_utc()
    doc = db["rate_limits"].find_one({"user_id": user_id, "date": today}) or {}
    current = doc.get(action, 0)

    if current >= limit:
        action_label = "document uploads" if action == "uploads" else "questions"
        raise HTTPException(
            status_code=429,
            detail={
                "error": "rate_limit_exceeded",
                "action": action,
                "used": current,
                "limit": limit,
                "message": (
                    f"Daily limit reached: {current} {action_label} used today. "
                    "Upgrade to Pro for unlimited access."
                ),
            },
        )

    db["rate_limits"].update_one(
        {"user_id": user_id, "date": today},
        {"$inc": {action: 1}, "$setOnInsert": {"user_id": user_id, "date": today}},
        upsert=True,
    )

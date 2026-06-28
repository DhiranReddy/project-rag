"""Weekly rate limit controller for Free tier users."""

from datetime import datetime, timezone, timedelta
from fastapi import HTTPException


def current_week_utc() -> str:
    """Return the date string of the current week's start (Monday) in UTC (used as the window key)."""
    now = datetime.now(timezone.utc)
    monday = now - timedelta(days=now.weekday())
    return monday.strftime("%Y-%m-%d")


def next_reset_utc() -> str:
    """Return the date string of the next Monday (when limits reset)."""
    now = datetime.now(timezone.utc)
    days_until_monday = 7 - now.weekday()
    next_monday = now + timedelta(days=days_until_monday)
    return next_monday.strftime("%Y-%m-%d")


def check_rate_limit(db, user: dict, action: str, limit: int) -> None:
    """Raise HTTP 429 if user has exceeded their weekly action quota, else increment."""
    if user.get("is_pro"):
        return  # Pro users are unlimited

    user_id = user["user_id"]
    week_start = current_week_utc()
    doc = db["rate_limits"].find_one({"user_id": user_id, "date": week_start}) or {}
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
                    f"Weekly limit reached: {current} {action_label} used this week. "
                    "Upgrade to Pro for unlimited access."
                ),
            },
        )

    db["rate_limits"].update_one(
        {"user_id": user_id, "date": week_start},
        {"$inc": {action: 1}, "$setOnInsert": {"user_id": user_id, "date": week_start}},
        upsert=True,
    )

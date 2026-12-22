"""Razorpay payments and webhook subscription router."""

import time
import logging
import json
import razorpay
from fastapi import APIRouter, Depends, HTTPException, Request

from src.config import Settings
from src.dependencies import current_user, get_settings, get_vector_store
from src.vector_store import VectorStore

router = APIRouter(prefix="/razorpay", tags=["payments"])
logger = logging.getLogger(__name__)


@router.post("/create-payment-link")
async def create_payment_link(
    user: dict = Depends(current_user),
    settings: Settings = Depends(get_settings),
):
    """Create a Razorpay payment link for the Pro subscription."""
    if not settings.razorpay_key_id or not settings.razorpay_key_secret:
        raise HTTPException(503, "Payment processing is not configured")
    if user.get("is_pro"):
        raise HTTPException(400, "You are already on the Pro plan")

    try:
        client = razorpay.Client(auth=(settings.razorpay_key_id, settings.razorpay_key_secret))
        payment_link = client.payment_link.create({
            "amount": settings.razorpay_pro_amount_paise,
            "currency": "INR",
            "accept_partial": False,
            "description": "Atlas Pro Subscription - 1 Month",
            "customer": {
                "name": user.get("name") or user.get("email"),
                "email": user.get("email"),
            },
            "notify": {
                "sms": False,
                "email": True
            },
            "reminder_enable": True,
            "notes": {
                "user_id": user["user_id"]
            },
            "callback_url": f"{settings.frontend_url}/dashboard?payment=success",
            "callback_method": "get"
        })
    except Exception as e:
        logger.exception("Razorpay payment link creation failed: %s", e)
        raise HTTPException(502, f"Failed to create payment link: {str(e)}")

    return {"checkout_url": payment_link.get("short_url")}


@router.post("/webhook")
async def razorpay_webhook(
    request: Request,
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    """Handle Razorpay webhook events (subscription lifecycle)."""
    if not settings.razorpay_webhook_secret:
        raise HTTPException(503, "Webhook handler is not configured")

    payload = await request.body()
    payload_str = payload.decode("utf-8")
    sig_header = request.headers.get("x-razorpay-signature", "")

    try:
        client = razorpay.Client(auth=(settings.razorpay_key_id, settings.razorpay_key_secret))
        client.utility.verify_webhook_signature(
            payload_str, sig_header, settings.razorpay_webhook_secret
        )
    except Exception as e:
        logger.warning("Razorpay webhook signature verification failed: %s", e)
        raise HTTPException(400, "Invalid signature")

    try:
        event = json.loads(payload_str)
    except Exception:
        raise HTTPException(400, "Invalid JSON payload")

    event_type = event.get("event")
    logger.info("Razorpay event received: %s", event_type)

    if event_type == "payment_link.paid":
        payload_data = event.get("payload", {})
        plink_entity = payload_data.get("payment_link", {}).get("entity", {})
        notes = plink_entity.get("notes", {})
        user_id = notes.get("user_id")
        
        payment_entity = payload_data.get("payment", {}).get("entity", {})
        payment_id = payment_entity.get("id")
        plink_id = plink_entity.get("id")

        if user_id:
            vs._db["users"].update_one(
                {"user_id": user_id},
                {"$set": {
                    "is_pro": True,
                    "razorpay_payment_id": payment_id,
                    "razorpay_payment_link_id": plink_id,
                    "pro_since": time.time(),
                }}
            )
            logger.info("User %s upgraded to Pro via Razorpay", user_id)

    return {"received": True}


@router.post("/create-order")
async def create_order(
    request: Request,
    user: dict = Depends(current_user),
    settings: Settings = Depends(get_settings),
):
    """Create a Razorpay order for Standard Checkout."""
    if not settings.razorpay_key_id or not settings.razorpay_key_secret:
        raise HTTPException(503, "Payment processing is not configured")
    
    # The price is set by the server only, never by the browser.
    amount = settings.razorpay_pro_amount_paise
    currency = "INR"
    receipt = f"rcpt_{int(time.time())}"

    try:
        client = razorpay.Client(auth=(settings.razorpay_key_id, settings.razorpay_key_secret))
        order_data = {
            "amount": amount,
            "currency": currency,
            "receipt": receipt,
            "notes": {"user_id": user["user_id"]},
        }
        logger.info("Creating Razorpay order with data: %s", order_data)
        order = client.order.create(data=order_data)
        return {
            "order_id": order["id"],
            "amount": order["amount"],
            "currency": order["currency"],
        }
    except Exception as e:
        logger.exception("Razorpay order creation failed: %s", e)
        raise HTTPException(502, f"Failed to create order: {str(e)}")


@router.post("/verify-payment")
async def verify_payment(
    request: Request,
    user: dict = Depends(current_user),
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
):
    """Verify payment signature and upgrade user to Pro tier."""
    if not settings.razorpay_key_id or not settings.razorpay_key_secret:
        raise HTTPException(503, "Payment processing is not configured")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON payload")

    payment_id = body.get("razorpay_payment_id")
    order_id = body.get("razorpay_order_id")
    signature = body.get("razorpay_signature")

    if not payment_id or not order_id or not signature:
        raise HTTPException(400, "Missing required fields")

    try:
        # Verify the signature
        client = razorpay.Client(auth=(settings.razorpay_key_id, settings.razorpay_key_secret))
        params_dict = {
            'razorpay_order_id': order_id,
            'razorpay_payment_id': payment_id,
            'razorpay_signature': signature
        }
        client.utility.verify_payment_signature(params_dict)
    except Exception as e:
        logger.warning("Razorpay signature verification failed for user %s: %s", user["user_id"], e)
        raise HTTPException(400, "Invalid signature or verification failed")

    # A valid signature only proves Razorpay saw this payment. Check that the order
    # was for the Pro price, belongs to this account, and was actually paid.
    try:
        order = client.order.fetch(order_id)
        payment = client.payment.fetch(payment_id)
    except Exception as e:
        logger.warning("Could not fetch Razorpay order %s for user %s: %s", order_id, user["user_id"], e)
        raise HTTPException(502, "Could not confirm the payment with Razorpay")
    if (
        order.get("amount") != settings.razorpay_pro_amount_paise
        or order.get("currency") != "INR"
        or (order.get("notes") or {}).get("user_id") != user["user_id"]
        or payment.get("order_id") != order_id
        or payment.get("status") not in ("authorized", "captured")
    ):
        logger.warning("Rejected payment %s for user %s: order or payment does not match", payment_id, user["user_id"])
        raise HTTPException(400, "This payment does not match a Pro order for your account")

    try:
        # Upgrade user to Pro
        vs._db["users"].update_one(
            {"user_id": user["user_id"]},
            {"$set": {
                "is_pro": True,
                "razorpay_payment_id": payment_id,
                "razorpay_order_id": order_id,
                "pro_since": time.time(),
            }}
        )
        logger.info("User %s upgraded to Pro via verified payment", user["user_id"])
        return {"status": "success", "message": "Payment verified successfully"}
    except Exception as e:
        logger.exception("Failed to upgrade user %s after verified payment: %s", user["user_id"], e)
        raise HTTPException(500, "Payment verified but the upgrade failed. Please contact support.")

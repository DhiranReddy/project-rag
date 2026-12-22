"""Payment checks: the server sets the price and only upgrades the account that paid."""
import asyncio
import types

import pytest
from fastapi import HTTPException

import src.routers.payments as payments

PRICE = 83000
SETTINGS = types.SimpleNamespace(razorpay_key_id="k", razorpay_key_secret="s", razorpay_pro_amount_paise=PRICE)
USER = {"user_id": "alice"}
BODY = {"razorpay_payment_id": "p1", "razorpay_order_id": "o1", "razorpay_signature": "sig"}
GOOD_ORDER = {"amount": PRICE, "currency": "INR", "notes": {"user_id": "alice"}}
PAID = {"order_id": "o1", "status": "captured"}


class _Users:
    def __init__(self):
        self.updated = []

    def update_one(self, query, update):
        self.updated.append(query)


class _Store:
    def __init__(self):
        self._db = {"users": _Users()}


class _Request:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def _fake_client(monkeypatch, order=None, payment=None):
    created = []
    client = types.SimpleNamespace(
        utility=types.SimpleNamespace(verify_payment_signature=lambda params: None),
        order=types.SimpleNamespace(
            fetch=lambda order_id: order,
            create=lambda data: created.append(data) or {"id": "o1", "amount": data["amount"], "currency": data["currency"]},
        ),
        payment=types.SimpleNamespace(fetch=lambda payment_id: payment),
    )
    monkeypatch.setattr(payments.razorpay, "Client", lambda auth: client)
    return created


def _verify(monkeypatch, order, payment):
    _fake_client(monkeypatch, order, payment)
    store = _Store()
    asyncio.run(payments.verify_payment(_Request(BODY), USER, SETTINGS, store))
    return store._db["users"].updated


def test_matching_payment_upgrades_the_account(monkeypatch):
    assert _verify(monkeypatch, GOOD_ORDER, PAID) == [{"user_id": "alice"}]


@pytest.mark.parametrize(
    "order,payment",
    [
        ({**GOOD_ORDER, "amount": 100}, PAID),
        ({**GOOD_ORDER, "notes": {"user_id": "bob"}}, PAID),
        (GOOD_ORDER, {**PAID, "status": "failed"}),
        (GOOD_ORDER, {**PAID, "order_id": "o2"}),
    ],
    ids=["cheap order", "another account's order", "unpaid", "payment for another order"],
)
def test_mismatched_payment_is_rejected(monkeypatch, order, payment):
    with pytest.raises(HTTPException) as err:
        _verify(monkeypatch, order, payment)
    assert err.value.status_code == 400


def test_order_price_comes_from_the_server(monkeypatch):
    created = _fake_client(monkeypatch)
    asyncio.run(payments.create_order(_Request({"amount": 100, "currency": "USD"}), USER, SETTINGS))
    assert created[0]["amount"] == PRICE
    assert created[0]["currency"] == "INR"
    assert created[0]["notes"] == {"user_id": "alice"}

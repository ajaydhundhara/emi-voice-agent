"""Mock tools. Nothing is really sent: the link tool waits like a real service would."""

import asyncio
import secrets

from .borrowers import Borrower

LINK_DELAY_S = 2.5


async def send_payment_link(borrower: Borrower) -> str:
    """Pretend to text a payment link to the registered number, and return it. Raises
    ConnectionError when the service is down; borrower LF010 always shows that case."""
    await asyncio.sleep(LINK_DELAY_S)
    if borrower.id == "LF010":
        raise ConnectionError("sms_service_unavailable")
    return f"https://pay.lumenfinance.example/{borrower.id.lower()}/{secrets.token_hex(4)}"

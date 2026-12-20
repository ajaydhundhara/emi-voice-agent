"""The structured record of a call. Code fills what it knows; the LLM reads the transcript for
the rest, and code checks its answer."""

import json
import re
from collections.abc import AsyncIterator, Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

Outcome = Literal[
    "will_pay_on_time",
    "already_paid",
    "promise_to_pay",
    "hardship",
    "dispute",
    "wrong_person",
    "callback_requested",
    "asked_to_stop",
    "verification_failed",
    "no_response",
    "unclear",
]
# The only outcomes possible when the borrower was never verified.
UNVERIFIED = {
    "wrong_person",
    "callback_requested",
    "asked_to_stop",
    "verification_failed",
    "no_response",
    "unclear",
}

OUTCOME_PROMPT = """\
You read the transcript of a loan reminder call and fill in a record. Return only a JSON object:
{"outcome": ..., "promise_to_pay_date": ..., "wants_human": ..., "notes": ...}

outcome is exactly one of:
- "will_pay_on_time": will pay by the due date
- "promise_to_pay": will pay on a date after the due date, or the EMI is already overdue and they \
gave a date
- "already_paid": says they have already paid
- "hardship": cannot pay because of money trouble, job loss or illness
- "dispute": says the amount is wrong or the loan is not theirs
- "wrong_person": a wrong number, or someone other than the borrower answered
- "callback_requested": asked to be called at another time
- "asked_to_stop": asked not to be called, and gave no other answer about the payment
- "unclear": none of these
If they gave a reason they cannot pay, or a dispute, choose that even if they were also angry.

promise_to_pay_date: the date they agreed to pay, as YYYY-MM-DD, or null if they gave none.
wants_human: true only if the caller asked to speak to a person.
notes: one short factual sentence in English.
"""


class Extracted(BaseModel):
    outcome: Outcome
    promise_to_pay_date: date | None = None
    wants_human: bool = False
    notes: str = ""


class CallOutcome(BaseModel):
    borrower_id: str
    verified: bool
    outcome: Outcome
    promise_to_pay_date: date | None
    payment_link_sent: bool
    escalate_to_human: bool
    notes: str


def parse(text: str) -> Extracted | None:
    """The model's JSON, also when it is wrapped in other text, or None if it is not valid."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return Extracted.model_validate(json.loads(match[0])) if match else None
    except (ValueError, ValidationError):
        return None


async def extract(
    transcript: list[tuple[str, str]],
    facts: str,
    stream: Callable[[list[dict]], AsyncIterator[str]],
) -> Extracted:
    """Ask the LLM, and once more if its answer is not valid."""
    lines = "\n".join(f"{role.upper()}: {text}" for role, text in transcript)
    messages = [{"role": "user", "content": f"{facts}\n\nTRANSCRIPT\n{lines}"}]
    for _ in range(2):
        answer = "".join([part async for part in stream(messages)])
        if found := parse(answer):
            return found
        messages += [
            {"role": "assistant", "content": answer or "{}"},
            {"role": "user", "content": "That is not valid. Return only the JSON object."},
        ]
    return Extracted(outcome="unclear", notes="The call could not be summarised.")


def settle(found: Extracted, *, today: date, due: date, verified: bool) -> Extracted:
    """Correct what code can check: an unverified caller, an impossible date, on time or late."""
    if not verified:
        outcome = found.outcome if found.outcome in UNVERIFIED else "unclear"
        return found.model_copy(update={"outcome": outcome, "promise_to_pay_date": None})
    day = found.promise_to_pay_date
    if day and not today <= day <= today + timedelta(days=90):
        day = None
    outcome = found.outcome
    if outcome in {"will_pay_on_time", "promise_to_pay"}:
        if day:
            outcome = "will_pay_on_time" if day <= due else "promise_to_pay"
        elif due < today:
            outcome = "promise_to_pay"  # nothing overdue can still be paid on time
    else:
        day = None
    return found.model_copy(update={"outcome": outcome, "promise_to_pay_date": day})


def save(record: CallOutcome, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(record.model_dump_json() + "\n")

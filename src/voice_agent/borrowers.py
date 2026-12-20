"""The mock borrowers, and the loan summary the agent is given once one is verified."""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "borrowers.json"


@dataclass(frozen=True)
class Borrower:
    id: str
    name: str
    name_hindi: str
    phone_last4: str
    language: str  # "en" or "hi": the language the call opens in
    loan_type: str
    emi_amount: int
    loan_amount: int
    emis_total: int
    emis_paid: int
    due_in_days: int  # relative to today, so the demo never goes stale; negative is overdue


def load_borrowers() -> dict[str, Borrower]:
    return {row["id"]: Borrower(**row) for row in json.loads(DATA.read_text(encoding="utf-8"))}


def rupees(amount: int) -> str:
    """Indian digit grouping: 250000 -> ₹2,50,000."""
    head, tail = str(amount)[:-3], str(amount)[-3:]
    groups = []
    while head:
        head, group = head[:-2], head[-2:]
        groups.insert(0, group)
    return "₹" + ",".join([*groups, tail])


def spoken_date(day: date) -> str:
    return f"{day.day} {day:%B}"


def ordinal(n: int) -> str:
    """24 -> "24th"."""
    suffix = "th" if n in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def loan_summary(b: Borrower, today: date) -> str:
    """Filled in by code, never written by an LLM, so the amounts and dates are always right."""
    due = spoken_date(today + timedelta(days=b.due_in_days))
    if b.due_in_days < 0:
        status = f"OVERDUE. It was due on {due}, {-b.due_in_days} days ago"
    elif b.due_in_days == 0:
        status = f"due today, {due}"
    else:
        status = f"upcoming, due on {due}, in {b.due_in_days} days"
    return (
        f"Loan: {b.loan_type} of {rupees(b.loan_amount)}. "
        f"EMI amount: {rupees(b.emi_amount)}. EMI status: {status}. "
        f"EMIs paid: {b.emis_paid} of {b.emis_total}, {b.emis_total - b.emis_paid} left. "
        f"Today is {today:%A}, {spoken_date(today)}."
    )

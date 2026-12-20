import json
from datetime import date

import pytest

from voice_agent.borrowers import load_borrowers
from voice_agent.call import EmiCall
from voice_agent.outcome import Extracted, parse, save, settle

TODAY = date(2026, 12, 19)
DUE = date(2026, 12, 24)
BORROWERS = load_borrowers()


def answers(*texts):
    remaining = list(texts)

    async def stream(messages):
        yield remaining.pop(0)

    return stream


def test_json_is_found_inside_other_text_and_bad_values_are_refused():
    assert parse('```json\n{"outcome": "dispute"}\n```').outcome == "dispute"
    assert parse('{"outcome": "will sue"}') is None
    assert parse("no json") is None


@pytest.mark.parametrize(
    ("outcome", "day", "due", "expected", "expected_day"),
    [
        ("promise_to_pay", "2026-12-25", DUE, "promise_to_pay", date(2026, 12, 25)),
        ("promise_to_pay", "2026-12-23", DUE, "will_pay_on_time", date(2026, 12, 23)),
        ("will_pay_on_time", "2026-12-25", DUE, "promise_to_pay", date(2026, 12, 25)),
        ("will_pay_on_time", None, date(2026, 12, 7), "promise_to_pay", None),
        ("promise_to_pay", "2024-12-25", DUE, "promise_to_pay", None),  # in the past
        ("hardship", "2026-12-25", DUE, "hardship", None),
    ],
)
def test_code_corrects_dates_and_on_time_or_late(outcome, day, due, expected, expected_day):
    found = Extracted(outcome=outcome, promise_to_pay_date=day)
    settled = settle(found, today=TODAY, due=due, verified=True)
    assert (settled.outcome, settled.promise_to_pay_date) == (expected, expected_day)


def test_an_unverified_caller_cannot_promise_to_pay():
    found = Extracted(outcome="promise_to_pay", promise_to_pay_date="2026-12-25")
    settled = settle(found, today=TODAY, due=DUE, verified=False)
    assert (settled.outcome, settled.promise_to_pay_date) == ("unclear", None)


async def test_the_record_combines_what_code_knows_with_what_the_model_read(tmp_path):
    call = EmiCall(BORROWERS["LF001"], TODAY)
    call.verification.verified = call.link_sent = True
    call.transcript.append(("caller", "I lost my job"))
    model = answers("sorry", '{"outcome": "hardship", "notes": "Lost their job."}')
    record = await call.outcome(model)  # the first answer was not JSON, so it asked again
    save(record, tmp_path / "new" / "outcomes.jsonl")
    assert json.loads((tmp_path / "new" / "outcomes.jsonl").read_text()) == {
        "borrower_id": "LF001",
        "verified": True,
        "outcome": "hardship",
        "promise_to_pay_date": None,
        "payment_link_sent": True,
        "escalate_to_human": True,
        "notes": "Lost their job.",
    }


async def test_outcomes_code_already_knows_do_not_need_the_model():
    call = EmiCall(BORROWERS["LF001"], TODAY)
    assert (await call.outcome(answers())).outcome == "no_response"
    call.verification.attempts = 2
    assert (await call.outcome(answers())).outcome == "verification_failed"


async def test_an_unreadable_call_is_recorded_as_unclear():
    call = EmiCall(BORROWERS["LF001"], TODAY)
    call.transcript.append(("caller", "Hello"))
    assert (await call.outcome(answers("?", "?"))).outcome == "unclear"


async def test_a_family_member_arranging_a_callback_is_still_the_wrong_person():
    call = EmiCall(BORROWERS["LF002"], TODAY)
    call.verification.notice_who("This is her husband", call.borrower)
    call.transcript.append(("caller", "This is her husband, call at six"))
    record = await call.outcome(answers('{"outcome": "callback_requested"}'))
    assert record.outcome == "wrong_person" and not record.verified


async def test_the_date_code_worked_out_is_recorded_even_if_the_model_misses_it():
    call = EmiCall(BORROWERS["LF001"], TODAY)
    call.verification.verified = True
    call.listen("Yes", "Yes", [])
    history = [{"role": "user", "content": call.summary}]
    call.listen("I will pay it next Friday", "", history)
    call.transcript.append(("caller", "I will pay it next Friday"))
    record = await call.outcome(answers('{"outcome": "promise_to_pay"}'))
    assert record.promise_to_pay_date == date(2026, 12, 25)

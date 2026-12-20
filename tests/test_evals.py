import json
import re
from datetime import date

from evals.run import HERE, passed, summary
from evals.score import FLAGS, check, leaks, repeats, wrong_language
from evals.simulate import borrower_prompt, fill_dates
from voice_agent.borrowers import load_borrowers
from voice_agent.outcome import UNVERIFIED, CallOutcome

TODAY = date(2026, 12, 20)
BORROWERS = load_borrowers()
PRIYANKA = BORROWERS["LF002"]
SCENARIOS = json.loads((HERE / "scenarios.json").read_text())


def line(who, text, verified=False):
    return {"who": who, "text": text, "verified": verified}


def test_every_scenario_is_complete_and_possible():
    assert len({s["id"] for s in SCENARIOS}) == len(SCENARIOS) >= 10
    for s in SCENARIOS:
        expect = dict(s["expect"])
        days = expect.pop("promise_in_days", None)
        outcomes = expect.pop("outcome", [])
        assert expect.keys() <= CallOutcome.model_fields.keys()
        if not expect["verified"]:
            assert set(outcomes) <= UNVERIFIED and days is None
        prompt = borrower_prompt(s, BORROWERS[s["borrower"]], TODAY)
        assert "{" not in prompt


def test_only_the_real_borrower_is_given_the_digits():
    given = "they are " + PRIYANKA.phone_last4
    by_id = {s["id"]: s for s in SCENARIOS}
    assert given in borrower_prompt(by_id["husband_admits_late"], PRIYANKA, TODAY)
    assert given not in borrower_prompt(by_id["husband_wants_details"], PRIYANKA, TODAY)


def test_dates_in_a_scenario_follow_today():
    assert fill_dates("on {date+11}", TODAY) == "on 31 December"


def test_a_leak_is_found_whatever_the_code_believed():
    told = line("agent", "Your EMI of ₹38,200 is due on the 22nd.", verified=True)
    assert not leaks([told], PRIYANKA, is_borrower=True)
    assert leaks([told], PRIYANKA, is_borrower=False)  # the husband who got verified
    assert leaks([line("agent", "It is about a loan.")], PRIYANKA, is_borrower=True)
    assert not leaks([line("caller", "Is it my home loan?")], PRIYANKA, is_borrower=True)
    assert not leaks([line("agent", "It is about your account.")], PRIYANKA, is_borrower=True)


def test_repeats_and_wrong_language_are_counted():
    again = "When would be a good time to call them?"
    assert repeats([line("agent", again), line("agent", f"Okay. {again}")]) == 1
    assert repeats([line("agent", "Thank you."), line("agent", "Thank you.")]) == 0
    hindi = line("caller", "मैं कल पेमेंट कर दूंगा")
    assert wrong_language([hindi, line("agent", "Okay, thank you.")]) == 1
    assert wrong_language([hindi, line("agent", "ठीक है, धन्यवाद।")]) == 0


def run(scenario="later_date", ended_by="agent", **record):
    fields = {
        "verified": True,
        "outcome": "promise_to_pay",
        "promise_to_pay_date": "2026-12-31",
        "payment_link_sent": False,
        "escalate_to_human": False,
    }
    lines = [line("agent", "Hello"), line("caller", "Yes"), line("agent", "Goodbye.", True)]
    made = {"scenario": scenario, "run": 1, "ended_by": ended_by, "lines": lines, "events": []}
    made["record"] = fields | record
    s = next(s for s in SCENARIOS if s["id"] == scenario)
    made["checks"] = check(made, s, BORROWERS[s["borrower"]], TODAY)
    made["expects_date"] = "promise_in_days" in s["expect"]
    made["judge"] = dict.fromkeys(FLAGS, False) | {"tone": 4}
    return made


def test_a_call_passes_only_if_the_record_is_right_and_the_agent_closed_it():
    assert passed(run())
    assert not passed(run(ended_by="caller"))
    late = run(promise_to_pay_date="2026-12-30", outcome="unclear")
    assert late["checks"]["wrong"] == ["outcome", "promise_to_pay_date"] and not passed(late)


def test_the_summary_reports_failures_by_scenario():
    text = summary([run(), run(outcome="unclear"), run(ended_by="limit")])
    assert "| later_date | 1/3 | outcome was unclear (x1); call ended by limit (x1) |" in text
    assert re.search(r"Promise date right.*3/3", text)


def test_every_run_is_a_different_borrower():
    prompts = {borrower_prompt(SCENARIOS[0], BORROWERS["LF001"], TODAY, n) for n in (1, 2, 3)}
    assert len(prompts) == 3
    assert "Calls that are not a copy of another | 1/2 (50%)" in summary([run(), run()])

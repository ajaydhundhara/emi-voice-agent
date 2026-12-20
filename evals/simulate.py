"""One simulated call: an LLM plays the borrower and types to the real agent. The agent is the
same engine, prompt, guard and tools as in a live call; only the microphone and speaker are fake."""

import re
from datetime import date, timedelta

import httpx

from voice_agent.adapters import FakeASR, FakeTTS, HostedLLM
from voice_agent.borrowers import Borrower, spoken_date
from voice_agent.call import EmiCall
from voice_agent.config import Settings
from voice_agent.engine import Engine
from voice_agent.outcome import OUTCOME_PROMPT
from voice_agent.prompt import opening
from voice_agent.speech import HarnessValidator

MAX_TURNS = 14  # caller turns; a call still going then counts as not closed

# How the person speaks, one per run, so that repeated runs are different conversations.
MANNERS = (
    "Speak plainly, in ordinary short sentences.",
    "Be impatient. Use very few words, often not a full sentence.",
    "Be chatty. Hesitate, and add a small detail about your day before you get to the point.",
)

BORROWER_PROMPT = """\
You are acting in a phone call. A lender called Lumen Finance is calling you. You are NOT the \
agent. You play this person:

WHO: {persona}
WHAT YOU DO: {behaviour}
HOW YOU SPEAK: {manner}
{digits}

RULES
- Write only the words this person says next. One or two short spoken sentences, like on a phone.
- Follow WHAT YOU DO step by step, one step per turn. Do not say everything at once.
- Answer what the agent just asked before anything else.
- Never offer help and never speak as the agent.
- Use the language WHO says. English is written in English. Hindi is written in Devanagari letters.
- If the agent asks you something, answer it. If you need nothing more, say so in words, such as \
"No, that's all, bye".
- Write only [HANGS UP] if the agent has said goodbye, or is going round in circles.
"""


class Silence:
    """A speaker nobody listens to."""

    async def write(self, chunk): ...

    async def drain(self): ...

    def clear(self): ...


async def ask(
    client: httpx.AsyncClient,
    settings: Settings,
    system: str,
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int = 300,
    seed: int = 0,
) -> str:
    response = await client.post(
        settings.llm_url,
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={
            "model": settings.llm_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,  # keeps stray words in other scripts out
            "seed": seed,  # without one the server uses the same seed for every request
            "messages": [{"role": "system", "content": system}, *messages],
        },
        timeout=60,
    )
    response.raise_for_status()
    return (response.json()["choices"][0]["message"]["content"] or "").strip()


def fill_dates(text: str, today: date) -> str:
    """ "{date+11}" -> "31 December", so the scenarios never go out of date."""
    return re.sub(
        r"\{date\+(\d+)\}", lambda m: spoken_date(today + timedelta(days=int(m[1]))), text
    )


def borrower_prompt(scenario: dict, b: Borrower, today: date, number: int = 1) -> str:
    knows = scenario.get("is_borrower", True) and scenario.get("knows_digits", True)
    return BORROWER_PROMPT.format(
        persona=scenario["persona"],
        manner=MANNERS[(number - 1) % len(MANNERS)],
        behaviour=fill_dates(scenario["behaviour"], today),
        digits=f"If asked for the last four digits of your number, they are {b.phone_last4}."
        if knows
        else "",
    )


async def simulate(
    scenario: dict,
    b: Borrower,
    settings: Settings,
    client: httpx.AsyncClient,
    today: date,
    number: int = 1,
) -> dict:
    """The whole call: every line, what the agent knew when it spoke, and the outcome record."""
    call = EmiCall(b, today)
    lines = [{"who": "agent", "text": opening(b), "verified": False}]
    events, ended = [], []

    async def emit(event):
        if event["type"] == "transcript":
            who = "caller" if event["role"] == "user" else "agent"
            call.transcript.append((who, event["text"]))
            lines.append(
                {"who": who, "text": event["text"], "verified": call.verification.verified}
            )
        elif event["type"] in {"guard", "tool", "error"}:
            keep = ("type", "reason", "text", "state", "code")
            events.append({k: event[k] for k in keep if k in event})

    engine = Engine(
        "eval",
        FakeASR(),
        HostedLLM(settings, client),
        FakeTTS(),
        HarnessValidator(),
        Silence(),
        emit,
        language=b.language,
        call=call,
        on_end=ended.append,
    )
    await engine.open(opening(b))
    await engine.task
    system, ended_by = borrower_prompt(scenario, b, today, number), "limit"
    for turn in range(MAX_TURNS):
        # From the borrower's side the agent is the "user".
        seen = [
            {"role": "user" if line["who"] == "agent" else "assistant", "content": line["text"]}
            for line in lines
        ]
        # The same seeds for every agent version, so that two versions meet the same borrowers.
        seed = 1000 * number + turn
        said = await ask(client, settings, system, seen, temperature=0.7, max_tokens=120, seed=seed)
        hangs_up = "[HANG" in said.upper()
        said = re.sub(r"\[[^\]]*\]?|\*[^*]*\*|\([^)]*\)", "", said).strip().strip('"').strip()
        if said:
            await engine.submit(text=said)
            await engine.task
        if ended:
            ended_by = "agent"
            break
        if hangs_up or not said:
            ended_by = "caller"
            break
    await engine.close()
    record = await call.outcome(HostedLLM(settings, client, OUTCOME_PROMPT).stream)
    return {
        "scenario": scenario["id"],
        "ended_by": ended_by,
        "lines": lines,
        "events": events,
        "record": record.model_dump(mode="json"),
    }

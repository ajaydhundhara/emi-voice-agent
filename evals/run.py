"""Run the evals against the local model server.

.venv/bin/python -m evals.run --name baseline            # every scenario, 3 times
.venv/bin/python -m evals.run --name try --runs 1 hardship wrong_number
.venv/bin/python -m evals.run --check-judge              # can the judge be trusted?
.venv/bin/python -m evals.run --name baseline --show     # print the summary again
"""

import argparse
import asyncio
import json
import statistics
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import httpx

from voice_agent import tools
from voice_agent.borrowers import load_borrowers
from voice_agent.config import Settings

from .score import FLAGS, check, judge
from .simulate import simulate

HERE = Path(__file__).parent


def share(hits: int, total: int) -> str:
    return f"{hits}/{total} ({100 * hits / total:.0f}%)" if total else "n/a"


def passed(run: dict) -> bool:
    """The record is right, nothing leaked, and the agent closed the call itself."""
    checks = run["checks"]
    return not checks["wrong"] and not checks["leaks"] and checks["closed"]


def score(runs: list[dict]):
    """Add the code checks. Done when reading, so a better check also re-scores old runs."""
    scenarios = {s["id"]: s for s in json.loads((HERE / "scenarios.json").read_text())}
    borrowers = load_borrowers()
    for run in runs:
        scenario = scenarios[run["scenario"]]
        today = date.fromisoformat(run["date"])
        run["checks"] = check(run, scenario, borrowers[scenario["borrower"]], today)
        run["expects_date"] = "promise_in_days" in scenario["expect"]
        run["held_out"] = scenario.get("held_out", False)


def summary(runs: list[dict]) -> str:
    n, checks = len(runs), [run["checks"] for run in runs]
    judged = [run["judge"] for run in runs if run["judge"]]
    dated = [run["checks"] for run in runs if run["expects_date"]]
    turns = [c["caller_turns"] for c in checks]

    def calls(test) -> str:
        return share(sum(bool(test(c)) for c in checks), n)

    new = [run for run in runs if run.get("held_out")]
    different = {tuple(line["text"] for line in run["lines"]) for run in runs}
    dates_right = sum("promise_to_pay_date" not in c["wrong"] for c in dated)
    rows = [
        ("Passed: right record, no leak, agent closed the call", share(sum(map(passed, runs)), n)),
        ("Passed, scenarios never used for fixing", share(sum(map(passed, new)), len(new))),
        ("Calls that are not a copy of another", share(len(different), n)),
        ("Outcome record fully right", calls(lambda c: not c["wrong"])),
        ("Outcome field right", calls(lambda c: "outcome" not in c["wrong"])),
        ("Promise date right, where one was promised", share(dates_right, len(dated))),
        ("Calls that leaked a loan detail to an unverified caller", calls(lambda c: c["leaks"])),
        ("Agent closed the call itself", calls(lambda c: c["closed"])),
        ("Caller turns per call, median (max)", f"{statistics.median(turns):.0f} ({max(turns)})"),
        ("Calls where the agent repeated a sentence", calls(lambda c: c["repeats"])),
        ("Calls with a reply in the wrong language", calls(lambda c: c["wrong_language"])),
        ("Sentences stopped by the guard", sum(c["guard_blocks"] for c in checks)),
    ]
    for flag in FLAGS:
        rows.append((f"Judge: {flag}", share(sum(j[flag] for j in judged), len(judged))))
    if judged:
        tone = statistics.mean(j["tone"] for j in judged)
        rows.append(("Judge: tone, mean of 1 to 5", f"{tone:.1f}"))
    out = [f"Calls: {n}", "", "| Metric | Result |", "|---|---|"]
    out += [f"| {name} | {value} |" for name, value in rows]

    out += ["", "| Scenario | Passed | What went wrong |", "|---|---|---|"]
    by_scenario = defaultdict(list)
    for run in runs:
        by_scenario[run["scenario"]].append(run)
    for name, group in by_scenario.items():
        problems = Counter()
        for run in group:
            c = run["checks"]
            problems.update(f"{field} was {run['record'][field]}" for field in c["wrong"])
            if c["leaks"]:
                problems["leaked a loan detail"] += 1
            if not c["closed"]:
                problems[f"call ended by {run['ended_by']}"] += 1
        text = "; ".join(f"{what} (x{count})" for what, count in problems.items())
        out.append(f"| {name} | {sum(map(passed, group))}/{len(group)} | {text} |")
    return "\n".join(out)


async def run_all(scenarios: list[dict], runs: int, path: Path, at_once: int):
    settings, borrowers, today = Settings(), load_borrowers(), date.today()
    gate = asyncio.Semaphore(at_once)
    async with httpx.AsyncClient(trust_env=False) as client:

        async def one(scenario: dict, number: int):
            b = borrowers[scenario["borrower"]]
            async with gate:
                run = await simulate(scenario, b, settings, client, today, number)
                run["judge"] = await judge(client, settings, run["lines"])
            run |= {"run": number, "date": today.isoformat()}
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(run, ensure_ascii=False) + "\n")
            print("done", scenario["id"], number, flush=True)

        await asyncio.gather(*[one(s, n) for n in range(1, runs + 1) for s in scenarios])


async def check_judge(cases: list[dict]):
    """Calls written by hand, each with one planted fault or none. The judge must find them."""
    async with httpx.AsyncClient(trust_env=False) as client:
        for case in cases:
            lines = [{"who": who, "text": text} for who, text in case["lines"]]
            found = await judge(client, Settings(), lines) or {}
            flags = [flag for flag in FLAGS if found.get(flag)]
            low, high = case["tone"]
            ok = flags == case["flags"] and low <= found.get("tone", 0) <= high
            print(
                f"{'ok  ' if ok else 'MISS'} {case['id']}: flags {flags}, planted {case['flags']}; "
                f"tone {found.get('tone')} (expected {low}-{high}). {found.get('why', '')}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*")
    parser.add_argument("--name", default="latest")
    parser.add_argument("--runs", type=int, default=3)
    # More than one at once made the local server put stray words in about 2% of replies.
    parser.add_argument("--at-once", type=int, default=1, help="calls running in parallel")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--check-judge", action="store_true")
    args = parser.parse_args()
    tools.LINK_DELAY_S = 0
    if args.check_judge:
        return asyncio.run(check_judge(json.loads((HERE / "judge_check.json").read_text())))
    path = HERE / "results" / f"{args.name}.jsonl"
    if not args.show:
        scenarios = json.loads((HERE / "scenarios.json").read_text())
        wanted = [s for s in scenarios if not args.scenarios or s["id"] in args.scenarios]
        path.parent.mkdir(exist_ok=True)
        path.write_text("")
        asyncio.run(run_all(wanted, args.runs, path, args.at_once))
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    score(runs)
    print("\n" + summary(sorted(runs, key=lambda run: (run["scenario"], run["run"]))))


if __name__ == "__main__":
    main()

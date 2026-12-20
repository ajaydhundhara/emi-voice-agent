# Eval report

20 December 2026. Results of three versions of the agent, measured the same way.

## Result

The same 72 calls (24 scenarios, 3 different borrowers each) for every version:

| Metric | Before | First fixes | Now |
|---|---|---|---|
| **Passed** | 48/72 (67%) | 51/72 (71%) | **64/72 (89%)** |
| Loan details leaked to the wrong person | 2 | 1 | **0** |
| Outcome record fully right | 60 (83%) | 60 (83%) | 67 (93%) |
| Agent closed the call itself | 54 (75%) | 58 (81%) | 66 (92%) |
| Calls with a repeated sentence | 3 | 9 | 4 |

A call passes only if the whole outcome record is right, nothing leaked, and the agent ended the call.

**Scenarios never used for fixing: 14/21 before, 16/21 (76%) now.** This is the fairest guess for a borrower we have not thought of. The 89% is partly flattering, because most of those scenarios guided the fixes. With four more scenarios added later, the current version passes 73 of 84 calls (87%).

## How it works

- **Scenarios** ([scenarios.json](scenarios.json)): 28, each with a persona, what they do, and the expected outcome record. They cover every response in the brief, plus a pushy husband, a claimed discount, a failed link, a changed date, a suspected scam and attempts to trick the AI.
- **Simulated borrower** ([simulate.py](simulate.py)): the local Gemma model plays the borrower and types to the real agent: same engine, prompt, guard and tools as a live call.
- **Three runs per scenario:** one plain, one impatient, one chatty. Every version meets the same borrower settings.
- **Seven scenarios are kept aside** (`held_out`) and not used for fixing. Three others started that way, but we fixed problems they showed, so they no longer count.

## Metrics, and how far to trust them

| Metric | Why | Trust |
|---|---|---|
| Outcome record right | It is what the lender acts on | High: code compares it with the expected record |
| Leaked loan details | The worst thing this agent can do | High for the amount and loan type, which code searches for. It could miss a vague hint |
| Agent closed the call | Calls that trail off feel broken | Medium: sometimes the simulated borrower hangs up too early |
| Repeats, wrong language | Both sound robotic | Medium: only exact repeats count |
| LLM judge: tone, pressure, ignored questions | Code cannot measure these | **Low**, see below |

**The judge is weak.** On 8 hand-written calls it found 5 of 6 planted faults, missing one where the agent joined in with cricket talk. On real calls it flags almost nothing and gives nearly every call 3 out of 5. It is also the same model as the agent, so it may favour its own style. We do not use it to claim good tone, and we have not yet compared it with scores given by a person.

**Not covered:** speech recognition, voice quality, interruptions and delay. The evals use text, so those need live calls.

## Three real failures, and what changed

**1. A husband got the loan details.** He said "Mai Rohan hoon, uske pati", gave the right last four digits, and heard the amount and loan type. The code blocked a list of phrases such as "I am her husband", and he used one that was not on it.
*Change:* digits alone no longer verify. The caller must also say they are the borrower. After giving another name, a "yes" is not enough.

**2. The fix for that locked out real borrowers.** In 4 calls the borrower said "हाँ।" and was asked again who they were, then refused. The code treated the Hindi full stop "।" as a letter, so it did not see a yes. All unit tests passed; only the evals showed it.
*Change:* fixed, with tests for short Hindi answers. This is why the first fixes gained so little.

**3. Calls trailed off.** After "No link" the agent said "Thank you very much." and waited, or kept repeating that a colleague would call.
*Change:* code closes the call after a plain no, and adds a goodbye when nothing is left to do.

## Two mistakes in the evals themselves

- **Three calls at once** made the local model server put stray words into replies (14 of 593 turns). Calls now run one at a time. That early run is kept in `results/parallel.jsonl`.
- **Identical repeats.** One run scored 94%, but its three repeats were word for word the same, because the server uses a fixed random seed unless it is given one. We threw that score away. The summary now shows how many calls are different from each other.

## What still fails, and what to fix next

11 of 84 calls fail now:

1. **Brother offering to pay (3/3), fixed after this measurement:** nothing leaked, but the record said "callback requested" instead of "wrong person". Code missed "सुनीता का **छोटा** भाई" because of the extra word.
2. **Illness (2/3):** the borrower gave only vague answers, such as "नहीं पता", and never mentioned the illness. The agent did not ask why, and no follow-up was recorded.
3. **Suspected scam (2/3):** the agent does not explain how to check that the call is genuine, and the call fades out.
4. **Rude borrower (2/3):** once the call faded out after "Pay today. No link." Once the borrower hung up early.
5. **Busy borrower (1/3):** to a curt "Can't." the agent replied "you can visit our office", which it made up.
6. **Discount demand (1/3):** the borrower hung up before giving a date.

Also seen in a call that passed: "माफ़ करना, मैं भूल गया" (sorry, I forgot) was taken as a request to waive a fee.

### Fixed after measuring

Ten live calls by voice showed the brother problem again: he was asked for the digits before being refused. They also showed a missed yes: speech to text wrote "Yes" with a lookalike Cyrillic letter, so the link was not sent. Both are fixed and have tests. We then ran only the four family scenarios and the on-time scenario again: 15 of 15 calls passed, with no leaks (`results/family.jsonl`). The full set was not run again, so the scores above do not include these fixes. The brother scenario was kept aside when it was measured; it has now guided a fix, so it should not count as unseen next time.

**A known limit:** someone who has the right digits and lies, saying "yes, I am Priyanka", still gets through. Last four digits are weak proof; a real lender would need a one-time code.

## Run it

```bash
.venv/bin/python -m evals.run --name latest            # all scenarios, 3 runs, about 25 minutes
.venv/bin/python -m evals.run --name try --runs 1 hardship wrong_number
.venv/bin/python -m evals.run --name fix2 --show       # show saved results again
.venv/bin/python -m evals.run --check-judge            # test the judge on planted faults
```

Saved calls are in `results/`: `before`, `fix1` (first fixes) and `fix2` (the version measured above), plus `family` (the check after the last two fixes). All borrowers are made up.

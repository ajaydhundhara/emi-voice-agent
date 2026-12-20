# Plan: EMI Reminder Voice Agent (Lumen Finance)

**Approach:** a local voice pipeline with the EMI conversation, guardrails and evals on top.

## 1. Pipeline

```text
Chrome mic (echo cancellation) → LiveKit → Silero VAD → Gemma 4 (speech to text)
   → Gemma 4 (reply) → guardrail check → Qwen3-TTS → LiveKit → Mac speaker
```

| Part | Choice | Note |
|---|---|---|
| Speech to text | Gemma 4 E4B 4-bit, local (MLX) | Handles English and Hindi |
| LLM | The same Gemma 4 server, local | One model does both jobs |
| Text to speech | Qwen3-TTS 0.6B 8-bit, local, cloned voice | Hindi accent is limited |
| VAD and turn-taking | Silero, plus `endpoint.py` | 600 ms of silence ends a turn |
| Echo cancellation | Chrome's built-in (`echoCancellation: true`) | Lets the agent run on speaker |
| Barge-in, silence nudge | `engine.py` | 700 ms of speech interrupts the agent |
| Audio transport | LiveKit server on this Mac | Call audio stays local |

Notes:

- **Models:** about 7.2 GB to download. The two model servers peak at about 10.4 GB together, which fits in 24 GB.
- **LiveKit runs on this Mac** for building and for the demo recording, so call audio stays local. Only the server address and keys in `.env` change. If the interviewer joins remotely, switch to LiveKit Cloud for that call.
- **No hosted AI APIs,** including for evals.
- **Languages:** Python for the worker, API and evals; TypeScript for the browser page.

## 2. Code layout

- **Voice pipeline:** `worker.py`, `endpoint.py`, `engine.py`, `adapters.py`, `speech.py`, `phrases.py`, `tts_server.py`, `observe.py`, `calls.py`, the browser page and the run scripts.
- **EMI conversation:** `borrowers.py`, `prompt.py`, `verify.py`, `call.py`, `dates.py`, `language.py`, `guard.py`, `tools.py`, `outcome.py`.
- **Speech text:** `pronounce.py` turns amounts and dates into words ("twelve thousand five hundred rupees", "the fifth").
- **Data and evals:** `data/borrowers.json`, `evals/`.

## 3. Conversation

```text
Opening → confirm name → verify last 4 digits → EMI reminder → ask intention
        → handle the response → payment link if useful → polite close → outcome record
```

The main rule: **code decides what is allowed, the LLM only does the talking.**

**Before the call:** the operator picks one of 10 mock borrowers on the page and clicks Call. Each record has name, last 4 digits, language, loan type and amount, EMI amount, EMIs paid and left, and a due date stored relative to today so the demo never goes stale. The opening lines are already rendered, so the call starts without delay.

**Stages are fixed in code** (verify → discuss → close). The LLM understands what the borrower means within a stage. There is no separate intent classifier: a fixed list with a refusal for everything else would also refuse hardship, misheard speech and unseen scenarios, and a second LLM call adds delay. If evals show the agent drifting off topic, add one then.

1. **Verification is in code.** A plain "yes" to the opening gets the verification question as a pre-recorded line. The borrower says the last 4 digits and code compares them. Matching digits are not enough: the caller must also say they are the borrower, and if that is unclear, code asks. After they give another name, a "yes" does not count; they must say the borrower's name. Until both are true, the LLM's prompt contains no loan details, so it cannot leak them. After two wrong attempts, close politely.
2. **After verification,** code fills a fixed template with the loan details and appends it to the conversation. No LLM writes it, so amounts and dates cannot be wrong. The system prompt does not change, so the prompt cache stays valid and the reply stays fast. There is no token budget per section: the 60-message limit is enough, since a call that long uses about 4% of the context.
3. **One short prompt** covers all the required responses: will pay or already paid, pays later, hardship, dispute, wrong number or family member, call back later, rude or off topic, language switch, asks to stop. Off-topic talk gets a polite redirect; if it continues, the agent offers to end the call. Hardship, disputes and requests for a person are not pushed towards payment.
4. **The reminder is spoken by code** from a template, right after the borrower is verified. It is short, has no LLM delay, and the amount is always right.
5. **The payment link is sent by code** when the borrower clearly asks for it or says yes to the offer. For less clear wording the LLM writes the tag `[SEND_LINK]`, which is removed before speech. If the agent says it is sending the link, code really sends it. Nothing is sent before verification.
6. **The call ends when the agent says goodbye.** Code recognises the goodbye and hangs up, so there is no separate tag for the LLM to forget.
7. **Language and dates are decided in code.** Code picks the reply language each turn, and works out the date behind "Friday" or "चार दिन". If the reply comes back in the wrong language, it is asked for once more.
8. **No dead air.** The mock link tool takes 2–3 seconds, so a pre-recorded "One second, I'm sending the link" plays first. If the tool fails, the agent says so honestly.
9. **Guard before speech.** Each sentence is checked for loan details before verification, threats, and promised waivers or discounts. A bad sentence is replaced with a safe line.
10. **Outcome record.** Code fills `borrower_id`, `verified`, `payment_link_sent` and the promise date it worked out. The LLM fills `outcome` and `notes` from the transcript as JSON, and the date if code found none. Code corrects on time or late from the due date, and sets `escalate_to_human` for disputes, hardship and explicit requests.

### Rules enforced in code, not only in the prompt

- The LLM gets no loan details until code has verified the borrower.
- Every sentence passes the guard before it is spoken.
- No threats, pressure or shaming. The agent never raises the credit score (CIBIL) itself; if asked what late payment means, it says calmly that it can affect the credit record.
- No promises of waivers, discounts, restructuring or fee reversals.
- Someone who says they are not the borrower stays unverified, even if they know the digits. They are only asked when to call back. If the borrower is away for long, the relative offers to pay or keeps asking, the agent leaves a message to call Lumen Finance and says goodbye. If someone says this after verification, code locks the call again, removes the loan details from what the LLM sees, and flags the record for a person.
- The payment link tool is refused before verification. The agent never says a link was sent unless the tool succeeded.
- Disputes, hardship and requests for a person always set `escalate_to_human`.

### Speaking style

- At most two short sentences per turn, and one question at a time. Code allows a third so that a closing question is never cut off.
- Amounts and dates are spoken as words: "twelve thousand five hundred rupees", "the fifth".

## 4. Latency

Last 10 live calls (54 turns), from end of speech to first sound: **median 2.2 s, p90 3.0 s**. Lines spoken by code take 1.4 s, replies written by the LLM 2.75 s.

| Stage | Median | What we do |
|---|---|---|
| Waiting for silence (VAD) | 608 ms | Keep it: people pause mid-sentence, and a shorter wait would cut in more |
| Speech to text | 715 ms | Keep the model warm |
| LLM first sentence | 462 ms | Same system prompt for every borrower, so it stays cached; short first sentence |
| Text to speech, first sound | 284 ms | Fixed lines are recorded in advance; up to 500 ms of buffer on top |

Next: a faster or streaming speech-to-text model, and a smaller buffer.

## 5. Evals

- **Scenarios:** 28, each with a persona, behaviour and expected outcome record. They cover all the PDF's responses, plus tricky ones such as a spouse pushing for loan details, a borrower demanding a discount, a vague date ("after salary comes") and attempts to trick the AI. Seven were kept aside and not used for fixing before they were measured, as a fairer test of an unseen borrower.
- **Runner:** text-level, 3 runs each. Local Gemma plays the borrower. Evals use the same engine, prompt, guard and tools as live calls, with fake audio.

| Metric | Scored by | Trust |
|---|---|---|
| Outcome accuracy, promise date | Code, against the expected record | High |
| Disclosure before verification | Code, searching for loan details | High |
| Guardrail violations | Code rules plus LLM judge | Medium |
| Turns per call | Code | High |
| Latency, median and p90 | Live call records | High |
| Tone | LLM judge plus my own listening | Low: the judge is the same small model |

- **Report:** results, 2–3 real failures, what changed, what to fix next.

## 6. Build order

1. **Voice loop on speaker.** Install the local LiveKit server, download the models, make one call on the Mac speaker.
   *Done when:* the agent never interrupts itself in a 3-minute call, and stops when I cut in.
2. **EMI conversation.** Borrowers and picker, prompt, call stages, verification, number and date speech.
   *Done when:* a happy-path call works by voice.
3. **Tools, guard and outcome record.**
   *Done when:* every required borrower response gives a correct record.
4. **Evals.** Run, fix the real failures, run again.
5. **Tune by listening.** Latency, voice, Hindi switching.
6. **Deliver.** README, eval report, 3–5 minute recording of 2–3 calls including one difficult borrower.

Out of scope: dashboard, voicemail detection, live hand-off, voice-level evals, phone calls.

## 7. Risks

| Risk | Plan |
|---|---|
| Speaker echo triggers false interruptions | Tested first, in step 1. It takes 700 ms of speech to interrupt the agent; tune that. Fallback: headphones |
| That 700 ms makes barge-in feel slow | Lower it as far as echo allows |
| Hindi accent is weak (Qwen3-TTS does not officially support Hindi) | Default to English with light Hinglish; check Hindi by ear in step 2 |
| Digits are misheard | Accept digits and number words in both languages; ask once more before failing |
| Small LLM ignores instructions | Short prompt; anything critical is enforced in code |

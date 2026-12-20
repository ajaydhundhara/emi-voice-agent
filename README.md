# EMI Reminder Voice Agent

A voice agent for a fictional lender, Lumen Finance. It calls a mock borrower in the browser, checks who they are, reminds them about their EMI, handles their answer, can send a mock payment link, and saves a structured outcome. It speaks English and Hindi. All models run locally on one Mac.

- **Run it:** [what you need](#what-you-need), [setup](#setup), [make a call](#make-a-call), [if something goes wrong](#if-something-goes-wrong)
- **Understand it:** [architecture](#architecture), [conversation](#how-the-conversation-is-structured), [design decisions](#key-design-decisions), [latency](#latency)
- **Check it:** [tests](#test), [evals](#evals), [eval report](evals/REPORT.md)
- **Original plan:** [PLAN.md](PLAN.md)

## What you need

| | |
|---|---|
| Computer | An Apple Silicon Mac. Built and tested on an M4 with 24 GB of memory. The two models use about 10 GB |
| Free disk space | About 9 GB: 7.2 GB for the models, the rest for packages |
| Software | [Homebrew](https://brew.sh), Python 3.11, Node.js 20.19+ or 22.12+, Google Chrome |
| Voice | A 5 to 15 second recording of one person speaking, which the agent's voice copies |

No API keys or paid accounts are needed.

## Setup

Run these in the project folder.

**1. Install the tools**

```bash
brew install livekit python@3.11 node
```

**2. Install the app and the model packages.** They use separate environments.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps
```

```bash
python3.11 -m venv .venv-models && .venv-models/bin/pip install -r requirements-models.lock
```

```bash
npm ci
```

**3. Create the settings file** with a random secret. The other settings work as they are.

```bash
sed "s/^INTERNAL_SECRET=.*/INTERNAL_SECRET=$(openssl rand -hex 32)/" .env.example > .env
```

**4. Download the models** (7.2 GB, only once)

```bash
.venv-models/bin/hf download mlx-community/gemma-4-e4b-it-4bit
```

```bash
.venv-models/bin/hf download mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit
```

**5. Add a voice.** The recording is not in the repository, and the agent cannot start without one. Record yourself or someone who agrees to it, for example with QuickTime Player, then convert the file:

```bash
afconvert -f WAVE -d LEI16@24000 -c 1 ~/Desktop/recording.m4a voices/priya.wav
```

Then write the exact words spoken into `voices/priya.txt`. More tips: [voices/README.md](voices/README.md).

## Make a call

```bash
scripts/voice up
```

This starts five services and waits until each is ready. The first start is slower, because the fixed lines are recorded in advance.

1. Open <http://localhost:8000> in Chrome and allow the microphone.
2. Choose a borrower and click **Call**. You play the borrower.
3. Say "yes", then the last four digits of their number. They are in `data/borrowers.json`; Rahul Sharma's are 4821.
4. The call ends when the agent says goodbye. The outcome appears on the page and is saved to `outcomes/outcomes.jsonl`.

**Good ones to try:** Rahul Sharma (English, EMI due soon), Amit Verma (Hindi, overdue), Kavita Joshi (her payment link always fails, to show how the agent handles it). Or say you are the borrower's husband and ask about the loan.

An outcome looks like this:

```json
{"borrower_id": "LF008", "verified": true, "outcome": "will_pay_on_time", "promise_to_pay_date": "2026-12-20", "payment_link_sent": false, "escalate_to_human": false, "notes": "Borrower confirmed they will pay the EMI today."}
```

| Command | What it does |
|---|---|
| `scripts/voice status` | Shows whether each service is running |
| `scripts/voice logs worker` | Follows one service's log |
| `scripts/voice down` | Stops everything |
| `scripts/voice up --fake` | Opens the page without models or microphone. You type and get a fixed reply, so this only checks the installation |

## If something goes wrong

| Problem | What to do |
|---|---|
| `No voices for ... model` | Add both `voices/priya.wav` and `voices/priya.txt` (step 5) |
| `Port ... is already in use` | Stop the program named in the message, then run `scripts/voice up` again |
| `... was not healthy after 600s` | The model is probably still downloading. Do step 4, then run `scripts/voice up` again |
| The page cannot hear you | Allow the microphone for `localhost` in Chrome and in macOS System Settings → Privacy & Security |
| Anything else | Run `scripts/voice status`, then read the log of the service that is not `ok` |

## Architecture

```mermaid
flowchart LR
  B["Chrome page<br/>microphone, speaker"] <-->|audio| L["LiveKit server<br/>:7880"]
  B -->|start and end call| A["API<br/>:8000"]
  L <-->|audio| W["Worker<br/>turn-taking and call rules"]
  A <--> W
  W -->|speech audio| G["Gemma 4 server :8081<br/>speech to text and replies"]
  W -->|checked sentences| Q["Qwen3-TTS server :8881<br/>text to speech"]
  W --> O["Outcome record"]
```

One turn of the call:

1. Chrome removes the echo and sends your voice through LiveKit to the worker.
2. Silero VAD notices that you stopped speaking, and Gemma turns the speech into text.
3. Code updates the call: who is verified, which date was named, what the LLM may know.
4. Code answers with a fixed line, or Gemma writes a short reply.
5. Code checks each sentence, then Qwen speaks it. If you talk over the agent, it stops.

| Path | What it does |
|---|---|
| `src/browser/` | Web page: microphone, speaker, transcript |
| `src/voice_agent/api.py`, `control.py` | Starts and ends calls, creates the LiveKit room |
| `src/voice_agent/worker.py` | Joins the room, runs VAD on the caller's audio |
| `src/voice_agent/endpoint.py` | Decides when the caller started, finished or interrupted |
| `src/voice_agent/engine.py` | Runs one turn: transcript → reply → speech, and stops on interruption |
| `data/borrowers.json`, `src/voice_agent/borrowers.py` | 10 mock borrowers, and the loan summary filled in by code |
| `src/voice_agent/prompt.py` | System prompt, opening and other fixed lines |
| `src/voice_agent/call.py` | The rules around the LLM: call stage, notes for each turn, link, goodbye |
| `src/voice_agent/guard.py` | Checks each sentence for leaks, threats and promises before it is spoken |
| `src/voice_agent/tools.py` | Mock payment link. It always fails for borrower LF010, to show that case |
| `src/voice_agent/outcome.py` | The outcome record, also saved to `outcomes/outcomes.jsonl` |
| `src/voice_agent/verify.py` | Checks the last 4 digits and that the caller says they are the borrower. The LLM gets no loan details until both are true |
| `src/voice_agent/language.py`, `dates.py` | Choose the reply language, and turn "next Friday" into a date |
| `src/voice_agent/pronounce.py` | Writes amounts and dates as words before speech |
| `src/voice_agent/adapters.py` | Talks to the Gemma and Qwen servers |
| `src/voice_agent/tts_server.py` | Local Qwen3-TTS server |
| `evals/` | Simulated borrowers, scoring, saved results and the report |

## How the conversation is structured

```text
Opening: "Am I speaking with ...?" → last 4 digits → EMI reminder → what will you do?
   → handle the answer → offer the payment link if useful → goodbye → outcome record
```

Code tracks the stage. On each turn it decides what the LLM may know and adds a short note, such as "the date is 25 December, say it back". The LLM then writes one or two short sentences, and code checks each one before it is spoken.

## Key design decisions

- **Code decides what is allowed, the LLM only does the talking.** Verification, dates, the payment link and ending the call are in code. A small model does not follow such rules every time.
- **The LLM gets no loan details until the caller is verified,** so it cannot leak them. The caller must give the right digits and also say they are the borrower. If they later say they are someone else, the call locks again.
- **The EMI reminder is a template, not LLM text.** The amount and date are always right, and it plays sooner.
- **Every sentence is checked before it is spoken** for leaks, threats and promised waivers.
- **Hardship, disputes and requests for a person** are flagged for a human, and the agent stops asking for payment.
- **No dead air:** "One second, I'm sending the link" plays while the mock tool runs. If the tool fails, the agent says so.

## Tech choices and trade-offs

| Choice | Why | Trade-off |
|---|---|---|
| Local Gemma 4 E4B for speech to text and replies | Free, private, and one model does both jobs | Less reliable than a large hosted model, so more rules live in code |
| Local Qwen3-TTS | Natural cloned voice, starts speaking in about 0.3 s | Hindi accent is weaker than English |
| LiveKit on the same Mac | Real-time audio both ways, with Chrome's echo cancellation | Browser only, no phone calls |

## Latency

From the moment the caller stops speaking to the agent's first sound, over the last 10 live calls (54 turns):

| | Median | p90 |
|---|---|---|
| All turns | 2.2 s | 3.0 s |
| Lines spoken by code | 1.4 s | |
| Replies written by the LLM | 2.75 s | |

About 0.6 s of this is waiting to be sure the caller has finished. Speech to text takes about 0.7 s.

What reduced it: common lines are written by code and the fixed ones are recorded in advance; the system prompt is the same for every borrower, so the server keeps it cached; and speech starts after the first sentence instead of the whole reply. LLM replies are still slower than a person. The next step would be a faster or streaming speech-to-text model.

## Test

```bash
.venv/bin/python -m pytest
```

The tests need no models or network. For code style, run `.venv/bin/ruff check .` and `npm run check`.

## Evals

The model server must be running (`scripts/voice up`). Do not make live calls during a run.

```bash
.venv/bin/python -m evals.run --name latest    # 28 scenarios, 3 runs each, about 25 minutes
.venv/bin/python -m evals.run --name try --runs 1 hardship wrong_number
```

It prints a summary and saves every call to `evals/results/`. [evals/REPORT.md](evals/REPORT.md) explains the metrics, the results and what still fails.

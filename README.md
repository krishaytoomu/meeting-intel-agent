# Meeting Intelligence Agent (LangGraph)

[![tests](https://github.com/krishaytoomu/meeting-intel-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/krishaytoomu/meeting-intel-agent/actions/workflows/tests.yml)

Turns a meeting transcript into **decisions, action items with owners and deadlines, deliverables, a recap email, and an Excel tracker**, and refuses to report anything it can't point to in the transcript.

At my internship I built a meeting agent on Microsoft's stack (Copilot Studio, Power Automate, Teams, Microsoft Graph) that turns meetings into decisions, owners, deadlines and trackers. This repo rebuilds that idea in the open with **LangGraph**, using made-up sample meetings, so the design is easy to read, test and measure.

```
$ meeting-agent samples/line3_downtime_review.txt --trace
parse: 21 lines, 4 attendees, 2 windows
extract[0] via rules: 2D 3A 0Del
extract[1] via rules: 2D 5A 2Del
validate: 0 hard issues, 0 soft
merge: 3 decisions, 6 actions, 2 deliverables, 0 flagged for review

Subject: Recap - Line 3 Downtime Review (Nov 18, 2026)
...
ACTION ITEMS
  - [Dana Ortiz] Send the purchase request for six bearing kits - due 2026-11-19
  - [Marcus Lee] Update the thresholds in the monitoring system - due 2026-11-20
  - [Marcus Lee] Add the gearbox alerts to the plant dashboard - due 2026-11-20
  - [Priya Shah] Write the downtime summary report and send it to this group first - due 2026-11-24
  ...
```

Full example output: [`docs/example_output/`](docs/example_output/) (recap, JSON, and the Excel tracker).

## How it works

```mermaid
graph TD
  START([start]) --> parse
  parse -. one Send per window .-> extract_window
  extract_window --> collect
  collect --> validate
  validate -. hard issues, under retry limit .-> repair
  repair --> validate
  validate -. clean or out of retries .-> merge
  merge --> render
  render --> END([end])
```

| Node | What it does | Why |
|---|---|---|
| `parse` | Reads title, date, attendees and `## Topic:` headers; splits the meeting into overlapping windows | Keeps each model call small; overlap catches items that span a boundary |
| `extract_window` | Runs in **parallel** (LangGraph `Send` fan-out), one per window; returns a Pydantic `SegmentExtraction` | Structured output instead of free text |
| `validate` | Checks every item: is the **evidence quote actually in the transcript**, is the owner an attendee, does the deadline resolve to a date | The main guard against hallucinated tasks |
| `repair` | Re-asks the model for only the windows with hard problems, passing the exact issues back | Self-correction loop, capped at `MAX_REPAIRS = 2` |
| `merge` | Resolves owners ("Marcus" → "Marcus Lee") and deadlines ("next Tuesday" → `2026-11-24`), then **dedupes** items restated later or repeated across windows | Meetings repeat themselves; trackers shouldn't |
| `render` | Writes the recap email; the CLI also writes JSON and a 3-tab Excel tracker (plus a "Needs Review" tab when something is flagged) | Output people actually use |

Anything still unsupported after the repair rounds is **dropped**, not shown as fact. Soft problems (no owner, a deadline it can't parse) are kept but listed under **"Needs a human check"**.

## Two extractors

- **`LLMExtractor`** is the real agent. It works with any chat model LangChain supports through `init_chat_model` (Claude, GPT, Gemini, a local Ollama model), with `with_structured_output(SegmentExtraction)`.
- **`RuleExtractor`** is a deterministic cue-phrase baseline ("I'll…", "Sam, can you…", "we decided…"). It lets the whole graph, tests and eval run **offline with no API key**, and gives the LLM a baseline to beat.

## Evaluation

`eval/run_eval.py` scores the agent against hand-labeled meetings in `samples/*.gold.json`: precision and recall on action items (owner must match), deadline accuracy, and decision recall.

Rules baseline, run offline:

| Meeting | Action items P / R / F1 | Deadlines | Decisions P / R |
|---|---|---|---|
| app_launch_standup | 1.00 / 1.00 / 1.00 | 3/3 | 1.00 / 1.00 |
| line3_downtime_review | 1.00 / 1.00 / 1.00 | 6/6 | 1.00 / 1.00 |
| supplier_quality_call | 0.20 / 0.25 / 0.22 | 0/1 | 1.00 / 0.00 |
| **Overall** | **0.71 / 0.77 / 0.74** | **9/10** | **1.00 / 0.57** |

The first two meetings use clear commitment phrases, so rules handle them. `supplier_quality_call` is written the way people actually talk ("That's on me then", "Send it my way", "Quarantine all of it. No exceptions.") and the rules mostly miss it. That gap is the reason for the LLM extractor. To score it:

```bash
MODEL=anthropic:claude-sonnet-4-5 ANTHROPIC_API_KEY=... python eval/run_eval.py --mode llm
```

## Run it

```bash
git clone https://github.com/krishaytoomu/meeting-intel-agent && cd meeting-intel-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# offline, no key needed
meeting-agent samples/line3_downtime_review.txt --out out --mode rules --trace

# with an LLM
pip install -e ".[anthropic]"          # or .[openai]
cp .env.example .env                    # set MODEL and your API key, then export them
meeting-agent samples/supplier_quality_call.txt --out out --mode llm --trace

pytest -q                               # 22 tests
python eval/run_eval.py --mode rules
```

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to see every node, model call and repair round in LangSmith.

Transcript format (flexible):

```
Title: Line 3 Downtime Review
Date: 2026-11-18
Attendees: Priya Shah, Marcus Lee, Dana Ortiz, Sam Okafor
## Topic: Spare parts
[00:02:20] Dana: We were out of the bearing kit for the second stop...
```

## Tests

`tests/` covers parsing, deadline resolution, owner matching, windowing, the **validation → repair loop** (a scripted fake model hallucinates an owner and a quote, then gets corrected), the retry cap, dedupe across overlapping windows, the Excel output and the CLI. CI runs them on Python 3.11–3.13 (`.github/workflows/tests.yml`).

## Project layout

```
src/meeting_agent/
  graph.py        LangGraph state, nodes, validation, dedupe
  extractors.py   LLMExtractor (init_chat_model + structured output) and RuleExtractor
  schemas.py      Pydantic models: Decision, ActionItem, Deliverable, Issue
  transcript.py   parsing, windows, owner + deadline resolution
  render.py       recap email + Excel tracker
  cli.py          `meeting-agent` command
eval/run_eval.py  precision / recall against labeled meetings
samples/          synthetic transcripts + gold labels
tests/            pytest suite
```

## Limits and next steps

- The LLM numbers aren't in the table yet; run the eval command above with a key.
- Three labeled meetings is a small eval set. More messy, real-sounding transcripts would make the numbers mean more.
- Next: speaker diarization input (Teams/Zoom VTT files), sending the recap through an email API with a human approval step (LangGraph `interrupt`), and writing to a shared tracker instead of a local file.

All sample meetings are fictional.

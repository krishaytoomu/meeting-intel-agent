"""Two interchangeable extractors.

- LLMExtractor: the real agent. Any chat model LangChain supports (Claude, GPT, Gemini,
  a local Ollama model) via `init_chat_model`, with Pydantic structured output.
- RuleExtractor: a deterministic, offline baseline. Lets the graph, tests and eval run
  with no API key, and gives the LLM something to be measured against.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from .schemas import ActionItem, Decision, Deliverable, Issue, SegmentExtraction
from .transcript import Utterance, render_window, resolve_person

SYSTEM_PROMPT = """You extract meeting outcomes for a project tracker.

From the transcript window, return:
- decisions: things the group agreed or chose. Not ideas, not questions.
- action_items: concrete tasks someone committed to or was asked to do.
  owner = the attendee responsible (use their name as listed in Attendees).
  due = the deadline phrase exactly as spoken ("Friday", "Dec 5"), or null.
- deliverables: artifacts that will be produced (deck, report, doc, dashboard, spec, proposal).

Rules:
- evidence MUST be an exact, contiguous quote copied from the transcript window.
- Only include items clearly supported by the transcript. Do not infer owners or dates.
- If nobody owns a task, set owner to null.
- Write tasks starting with a verb. Keep each item to one sentence.
"""

REPAIR_PROMPT = """Your previous extraction had problems:
{issues}

Fix them using ONLY the transcript. Copy evidence quotes exactly. If an owner is not an
attendee, pick the right attendee or set owner to null. If an item has no support in the
transcript, drop it. Return the full corrected extraction."""


class Extractor(Protocol):
    name: str

    def extract(self, window: list[Utterance], attendees: list[str]) -> SegmentExtraction: ...

    def repair(self, window_text: str, attendees: list[str], previous: SegmentExtraction,
               issues: list[Issue]) -> SegmentExtraction: ...


# --------------------------------------------------------------------------- LLM

class LLMExtractor:
    """Model is chosen with MODEL, e.g. 'anthropic:claude-sonnet-4-5', 'openai:gpt-4.1-mini',
    'ollama:llama3.1'. Requires the matching langchain-<provider> package and API key."""

    def __init__(self, model: str | None = None, temperature: float = 0.0):
        from langchain.chat_models import init_chat_model

        self.model_name = model or os.environ["MODEL"]
        self.name = f"llm:{self.model_name}"
        llm = init_chat_model(self.model_name, temperature=temperature)
        self.structured = llm.with_structured_output(SegmentExtraction)

    def _messages(self, window_text: str, attendees: list[str]):
        return [
            ("system", SYSTEM_PROMPT),
            ("human", f"Attendees: {', '.join(attendees)}\n\nTranscript window:\n{window_text}"),
        ]

    def extract(self, window, attendees):
        return self.structured.invoke(self._messages(render_window(window), attendees))

    def repair(self, window_text, attendees, previous, issues):
        msgs = self._messages(window_text, attendees)
        msgs.append(("ai", previous.model_dump_json()))
        msgs.append(("human", REPAIR_PROMPT.format(issues="\n".join(f"- {i.detail}" for i in issues))))
        return self.structured.invoke(msgs)


# --------------------------------------------------------------------------- rules

DECISION_RE = re.compile(
    r"\b(?:we(?:'ll| will| are|'re) go(?:ing)? with|let's go with|we decided|decision is|"
    r"we agreed|agreed to|we're going to|we are going to|final answer is)\b", re.I)
SELF_ACTION_RE = re.compile(r"\b(?:I'll|I will|I can|I'm going to|let me)\s+(?P<task>[^.?!]+)", re.I)
ASK_ACTION_RE = re.compile(
    r"\b(?P<who>[A-Z][a-z]+),?\s+(?:can|could|would) you\s+(?P<task>[^.?!]+)", re.I)
THIRD_ACTION_RE = re.compile(r"\b(?P<who>[A-Z][a-z]+) (?:will|is going to|owns)\s+(?P<task>[^.?!]+)")
ACTION_TAG_RE = re.compile(r"action item[:,]?\s*(?P<who>[A-Z][a-z]+)\s+(?:to\s+)?(?P<task>[^.?!]+)", re.I)
DEADLINE_RE = re.compile(
    r"\b(?:by|before|due|on|until)\s+(?P<due>(?:next\s+)?(?:monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|tomorrow|today|eod|end of (?:the )?(?:day|week|month)|next week|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}|\d{4}-\d{2}-\d{2}))", re.I)
ARTIFACT_NOUNS = r"(?:deck|report|doc|document|dashboard|spec|proposal|slides|summary|plan|checklist|SOP|memo)"
DELIVERABLE_RE = re.compile(
    r"\b(?:write|build|create|draft|prepare|make|put together|design)\s+(?:up\s+)?(?:the |a |an |our |new )?"
    r"(?P<name>(?:[\w-]+ ){0,4}?" + ARTIFACT_NOUNS + r"(?: " + ARTIFACT_NOUNS + r")?)\b", re.I)
BARE_DEADLINE_RE = re.compile(r"\b(?P<due>today|tomorrow|tonight|EOD)\b", re.I)
SKIP_TASK_RE = re.compile(r"^(?:do that|do it|help|try|think|check)\b", re.I)


def _clean_task(task: str) -> str:
    task = BARE_DEADLINE_RE.sub("", DEADLINE_RE.sub("", task)).strip(" ,;-")
    task = re.sub(r"\s+", " ", task)
    task = re.sub(r"^(?:please|also|just|go ahead and)\s+", "", task, flags=re.I)
    task = re.sub(r"\s+(?:like I said|as discussed|as we said|too|as well)$", "", task, flags=re.I)
    return task[:1].upper() + task[1:] if task else task


class RuleExtractor:
    """Cue-phrase baseline. High precision on clearly-stated commitments, misses anything
    implied. Exists so everything runs offline and so the LLM has a baseline to beat."""

    name = "rules"

    def extract(self, window, attendees):
        out = SegmentExtraction()
        for u in window:
            for sentence in re.split(r"(?<=[.?!])\s+", u.text):
                self._sentence(sentence, u, attendees, out)
        return out

    def _sentence(self, s: str, u: Utterance, attendees: list[str], out: SegmentExtraction):
        if DECISION_RE.search(s) and "?" not in s:
            text = re.sub(r"^(?:so|then|okay|ok|great|good|yes|alright)[,]?\s+", "", s.strip(), flags=re.I)
            out.decisions.append(Decision(text=text[:1].upper() + text[1:], made_by=u.speaker, evidence=s.strip(), topic=u.topic))
            return
        owner, task = None, None
        if m := ACTION_TAG_RE.search(s):
            owner, task = m["who"], m["task"]
        elif (m := ASK_ACTION_RE.search(s)) and resolve_person(m["who"], attendees):
            owner, task = m["who"], m["task"]
        elif (m := THIRD_ACTION_RE.search(s)) and resolve_person(m["who"], attendees):
            owner, task = m["who"], m["task"]
        elif m := SELF_ACTION_RE.search(s):
            owner, task = u.speaker, m["task"]
        if not task or SKIP_TASK_RE.match(task.strip()):
            return
        d = DEADLINE_RE.search(s) or BARE_DEADLINE_RE.search(s)
        due = d["due"] if d else None
        owner_full = resolve_person(owner, attendees) or owner
        out.action_items.append(ActionItem(task=_clean_task(task), owner=owner_full, due=due,
                                           evidence=s.strip(), topic=u.topic))
        if dm := DELIVERABLE_RE.search(task):
            name = dm["name"].strip()
            out.deliverables.append(Deliverable(name=name[:1].upper() + name[1:], owner=owner_full,
                                                due=due, evidence=s.strip()))

    def repair(self, window_text, attendees, previous, issues):
        # Rules can't re-read the transcript differently; drop anything flagged as unsupported.
        bad = {i.item for i in issues if i.kind in ("no_evidence", "empty")}
        return SegmentExtraction(
            decisions=[d for d in previous.decisions if d.text not in bad],
            action_items=[a for a in previous.action_items if a.task not in bad],
            deliverables=[d for d in previous.deliverables if d.name not in bad],
        )


def get_extractor(mode: str | None = None) -> Extractor:
    """mode: 'rules', 'llm', or None (= llm if MODEL is set, else rules)."""
    mode = mode or ("llm" if os.environ.get("MODEL") else "rules")
    return LLMExtractor() if mode == "llm" else RuleExtractor()

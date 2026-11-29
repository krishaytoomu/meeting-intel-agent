"""The LangGraph workflow.

    parse ─▶ fan-out: extract_window (one per transcript window, in parallel)
          ─▶ collect ─▶ validate ─┬─▶ repair ─▶ validate   (up to MAX_REPAIRS rounds)
                                  └─▶ merge (dedupe + resolve deadlines) ─▶ render ─▶ END
"""

from __future__ import annotations

import operator
import re
from difflib import SequenceMatcher
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .extractors import Extractor, get_extractor
from .render import render_recap
from .schemas import ActionItem, Decision, Deliverable, Issue, SegmentExtraction
from .transcript import Transcript, parse_transcript, render_window, resolve_deadline, resolve_person, windows

MAX_REPAIRS = 2
HARD_ISSUES = {"no_evidence", "unknown_owner", "empty"}


class State(TypedDict, total=False):
    raw: str
    transcript: Transcript
    window_texts: list[str]
    extractions: Annotated[list[tuple[int, SegmentExtraction]], operator.add]  # filled by parallel workers
    by_window: dict[int, SegmentExtraction]
    window_issues: dict[int, list[Issue]]
    repairs: int
    decisions: list[Decision]
    action_items: list[ActionItem]
    deliverables: list[Deliverable]
    review: list[Issue]
    recap: str
    trace: Annotated[list[str], operator.add]


class WindowTask(TypedDict):
    idx: int
    window: list
    attendees: list[str]


# ----------------------------------------------------------------------------- helpers

def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9' ]+", " ", re.sub(r"\s+", " ", s)).strip()


def _supported(evidence: str, text: str) -> bool:
    e = _norm(evidence)
    return bool(e) and e in _norm(text)


STOP = set("the a an to of for in on and or by with this that these those our my your it be is are "
           "will can could would should i we you they them me us".split())


def _content(s: str) -> set[str]:
    return {w.rstrip("s") for w in _norm(s).split() if w not in STOP and len(w) > 2}


def _similar(a: str, b: str, threshold: float = 0.75) -> bool:
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio() >= threshold


def _same_item(m, it, key: str) -> bool:
    """Duplicate if the text is near-identical, or if owner and deadline match and most of
    the shorter item's content words appear in the other ("update the alert thresholds"
    restated later as "update the thresholds in the monitoring system")."""
    a, b = getattr(m, key), getattr(it, key)
    m_owner, i_owner = getattr(m, "owner", None), getattr(it, "owner", None)
    if m_owner and i_owner and resolve_person(m_owner, [i_owner]) is None and m_owner != i_owner:
        return False
    if _similar(a, b):
        return True
    ca, cb = _content(a), _content(b)
    if not ca or not cb:
        return False
    overlap = len(ca & cb) / min(len(ca), len(cb))
    same_due = getattr(m, "due_date", None) == getattr(it, "due_date", None) or getattr(m, "due", None) == getattr(it, "due", None)
    return bool(m_owner and m_owner == i_owner and same_due and overlap >= 0.6)


def validate_extraction(ext: SegmentExtraction, window_text: str, attendees: list[str],
                        meeting_date=None) -> list[Issue]:
    issues: list[Issue] = []
    for d in ext.decisions:
        if not d.text.strip():
            issues.append(Issue(kind="empty", item_type="decision", item=d.text, detail="Empty decision."))
        elif not _supported(d.evidence, window_text):
            issues.append(Issue(kind="no_evidence", item_type="decision", item=d.text,
                                detail=f"Decision '{d.text}' quotes text not found in the transcript."))
    for a in ext.action_items:
        if not a.task.strip():
            issues.append(Issue(kind="empty", item_type="action_item", item=a.task, detail="Empty task."))
            continue
        if not _supported(a.evidence, window_text):
            issues.append(Issue(kind="no_evidence", item_type="action_item", item=a.task,
                                detail=f"Action '{a.task}' quotes text not found in the transcript."))
        if a.owner is None:
            issues.append(Issue(kind="missing_owner", item_type="action_item", item=a.task,
                                detail=f"Action '{a.task}' has no owner."))
        elif resolve_person(a.owner, attendees) is None:
            issues.append(Issue(kind="unknown_owner", item_type="action_item", item=a.task,
                                detail=f"Owner '{a.owner}' of '{a.task}' is not an attendee ({', '.join(attendees)})."))
        if a.due and meeting_date and resolve_deadline(a.due, meeting_date) is None:
            issues.append(Issue(kind="bad_deadline", item_type="action_item", item=a.task,
                                detail=f"Couldn't turn deadline '{a.due}' for '{a.task}' into a date."))
    for d in ext.deliverables:
        if not _supported(d.evidence, window_text):
            issues.append(Issue(kind="no_evidence", item_type="deliverable", item=d.name,
                                detail=f"Deliverable '{d.name}' quotes text not found in the transcript."))
    return issues


def _merge_items(items: list, key: str) -> list:
    """Topic threading across windows: the same item is often restated later in a meeting
    or appears twice because windows overlap. Keep one, filling in owner/deadline gaps."""
    merged: list = []
    for it in items:
        dup = next((m for m in merged if _same_item(m, it, key)), None)
        if dup is None:
            merged.append(it.model_copy())
            continue
        for f in ("owner", "due", "due_date", "made_by", "topic"):
            if hasattr(dup, f) and getattr(dup, f) is None and getattr(it, f, None) is not None:
                setattr(dup, f, getattr(it, f))
        if len(getattr(it, key)) > len(getattr(dup, key)):
            setattr(dup, key, getattr(it, key))
    return merged


# ----------------------------------------------------------------------------- graph

def build_graph(extractor: Extractor | None = None, window_size: int = 12, overlap: int = 2):
    ex = extractor or get_extractor()

    def parse(state: State) -> dict[str, Any]:
        t = parse_transcript(state["raw"])
        ws = windows(t.utterances, window_size, overlap) if t.utterances else []
        return {"transcript": t, "window_texts": [render_window(w) for w in ws], "repairs": 0,
                "trace": [f"parse: {len(t.utterances)} lines, {len(t.attendees)} attendees, {len(ws)} windows"]}

    def fan_out(state: State):
        t = state["transcript"]
        ws = windows(t.utterances, window_size, overlap) if t.utterances else []
        if not ws:
            return "collect"
        return [Send("extract_window", WindowTask(idx=i, window=w, attendees=t.attendees)) for i, w in enumerate(ws)]

    def extract_window(task: WindowTask) -> dict[str, Any]:
        ext = ex.extract(task["window"], task["attendees"])
        return {"extractions": [(task["idx"], ext)],
                "trace": [f"extract[{task['idx']}] via {ex.name}: {len(ext.decisions)}D "
                          f"{len(ext.action_items)}A {len(ext.deliverables)}Del"]}

    def collect(state: State) -> dict[str, Any]:
        return {"by_window": {i: e for i, e in sorted(state.get("extractions", []), key=lambda x: x[0])}}

    def validate(state: State) -> dict[str, Any]:
        t = state["transcript"]
        wi = {i: validate_extraction(e, state["window_texts"][i], t.attendees, t.meeting_date)
              for i, e in state["by_window"].items()}
        hard = sum(1 for v in wi.values() for x in v if x.kind in HARD_ISSUES)
        return {"window_issues": wi, "trace": [f"validate: {hard} hard issues, "
                                               f"{sum(len(v) for v in wi.values()) - hard} soft"]}

    def route_after_validate(state: State) -> str:
        hard = any(x.kind in HARD_ISSUES for v in state["window_issues"].values() for x in v)
        return "repair" if hard and state.get("repairs", 0) < MAX_REPAIRS else "merge"

    def repair(state: State) -> dict[str, Any]:
        t, by = state["transcript"], dict(state["by_window"])
        fixed = 0
        for i, issues in state["window_issues"].items():
            hard = [x for x in issues if x.kind in HARD_ISSUES]
            if hard:
                by[i] = ex.repair(state["window_texts"][i], t.attendees, by[i], hard)
                fixed += 1
        return {"by_window": by, "repairs": state.get("repairs", 0) + 1,
                "trace": [f"repair round {state.get('repairs', 0) + 1}: re-ran {fixed} window(s)"]}

    def merge(state: State) -> dict[str, Any]:
        t = state["transcript"]
        full_text = "\n".join(state["window_texts"])
        exts = [state["by_window"][i] for i in sorted(state["by_window"])]
        all_actions = [a.model_copy() for e in exts for a in e.action_items]
        all_delivs = [d.model_copy() for e in exts for d in e.deliverables]
        for x in all_actions + all_delivs:  # normalize before dedupe so "Marcus" == "Marcus Lee"
            x.owner = resolve_person(x.owner, t.attendees) or x.owner
            x.due_date = resolve_deadline(x.due, t.meeting_date)
        decisions = _merge_items([d for e in exts for d in e.decisions], "text")
        actions = _merge_items(all_actions, "task")
        delivs = _merge_items(all_delivs, "name")
        # anything still unsupported after repairs is dropped, not shown as fact
        decisions = [d for d in decisions if _supported(d.evidence, full_text)]
        kept_actions = [a for a in actions if _supported(a.evidence, full_text)]
        delivs = [d for d in delivs if _supported(d.evidence, full_text)]
        final = SegmentExtraction(decisions=decisions, action_items=kept_actions, deliverables=delivs)
        review = [x for x in validate_extraction(final, full_text, t.attendees, t.meeting_date)
                  if x.kind != "no_evidence"]
        return {"decisions": decisions, "action_items": kept_actions, "deliverables": delivs, "review": review,
                "trace": [f"merge: {len(decisions)} decisions, {len(kept_actions)} actions, "
                          f"{len(delivs)} deliverables, {len(review)} flagged for review"]}

    def render(state: State) -> dict[str, Any]:
        return {"recap": render_recap(state["transcript"], state["decisions"], state["action_items"],
                                      state["deliverables"], state["review"])}

    g = StateGraph(State)
    g.add_node("parse", parse)
    g.add_node("extract_window", extract_window)
    g.add_node("collect", collect)
    g.add_node("validate", validate)
    g.add_node("repair", repair)
    g.add_node("merge", merge)
    g.add_node("render", render)
    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", fan_out, ["extract_window", "collect"])
    g.add_edge("extract_window", "collect")
    g.add_edge("collect", "validate")
    g.add_conditional_edges("validate", route_after_validate, {"repair": "repair", "merge": "merge"})
    g.add_edge("repair", "validate")
    g.add_edge("merge", "render")
    g.add_edge("render", END)
    return g.compile()


def run_meeting(raw: str, extractor: Extractor | None = None, **kw) -> State:
    return build_graph(extractor, **kw).invoke({"raw": raw})

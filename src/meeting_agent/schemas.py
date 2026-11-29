"""Typed outputs. Every extracted item carries an evidence quote so it can be checked
against the transcript (the main guard against hallucinated tasks)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Decision(BaseModel):
    text: str = Field(description="The decision, written as one clear sentence.")
    made_by: Optional[str] = Field(default=None, description="Attendee who stated or owns the decision.")
    evidence: str = Field(description="Exact quote from the transcript that supports this decision.")
    topic: Optional[str] = None


class ActionItem(BaseModel):
    task: str = Field(description="What needs to be done, starting with a verb.")
    owner: Optional[str] = Field(default=None, description="Attendee responsible. Must be someone in the meeting.")
    due: Optional[str] = Field(default=None, description="Deadline as said in the meeting, e.g. 'Friday' or 'Dec 5'.")
    due_date: Optional[str] = Field(default=None, description="Deadline resolved to YYYY-MM-DD (filled by the agent).")
    evidence: str = Field(description="Exact quote from the transcript that supports this action item.")
    topic: Optional[str] = None


class Deliverable(BaseModel):
    name: str = Field(description="The artifact to be produced: a deck, report, doc, dashboard, etc.")
    owner: Optional[str] = None
    due: Optional[str] = None
    due_date: Optional[str] = None
    evidence: str


class SegmentExtraction(BaseModel):
    """What the extractor returns for one window of the transcript."""

    decisions: list[Decision] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    deliverables: list[Deliverable] = Field(default_factory=list)


class Issue(BaseModel):
    kind: Literal["unknown_owner", "missing_owner", "bad_deadline", "no_evidence", "empty"]
    item_type: Literal["decision", "action_item", "deliverable"]
    item: str
    detail: str

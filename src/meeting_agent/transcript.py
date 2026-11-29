"""Transcript parsing, windowing, and deadline resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

LINE_RE = re.compile(r"^\s*(?:\[(?P<ts>[\d:]+)\]\s*)?(?P<speaker>[A-Z][\w.'-]*(?: [A-Z][\w.'-]*)?):\s*(?P<text>.+)$")
HEADER_RE = re.compile(r"^\s*(?P<key>Title|Date|Attendees)\s*:\s*(?P<val>.+)$", re.I)
TOPIC_RE = re.compile(r"^\s*#+\s*(?:Topic\s*:\s*)?(?P<topic>.+)$", re.I)


@dataclass
class Utterance:
    speaker: str
    text: str
    ts: str | None = None
    topic: str | None = None


@dataclass
class Transcript:
    title: str = "Meeting"
    meeting_date: date | None = None
    attendees: list[str] = field(default_factory=list)
    utterances: list[Utterance] = field(default_factory=list)
    raw: str = ""


def parse_transcript(raw: str) -> Transcript:
    """Parse a plain-text transcript.

    Expected (flexible) format:
        Title: Line 3 downtime review
        Date: 2026-11-20
        Attendees: Priya Shah, Marcus Lee, Dana Ortiz
        ## Topic: Sensor alerts
        [00:01:12] Priya: ...
    """
    t = Transcript(raw=raw)
    topic = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        h = HEADER_RE.match(line)
        if h and not t.utterances:
            key, val = h["key"].lower(), h["val"].strip()
            if key == "title":
                t.title = val
            elif key == "date":
                t.meeting_date = date.fromisoformat(val[:10])
            elif key == "attendees":
                t.attendees = [a.strip() for a in val.split(",") if a.strip()]
            continue
        m_topic = TOPIC_RE.match(line)
        if m_topic:
            topic = m_topic["topic"].strip()
            continue
        m = LINE_RE.match(line)
        if m:
            t.utterances.append(Utterance(m["speaker"], m["text"].strip(), m["ts"], topic))
        elif t.utterances:  # continuation of the previous speaker's line
            t.utterances[-1].text += " " + line.strip()
    if not t.attendees:
        seen: list[str] = []
        for u in t.utterances:
            if u.speaker not in seen:
                seen.append(u.speaker)
        t.attendees = seen
    return t


def windows(utterances: list[Utterance], size: int = 12, overlap: int = 2) -> list[list[Utterance]]:
    """Split a long meeting into overlapping windows so each LLM call stays small.
    Overlap keeps items that span a boundary; duplicates are merged later."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    out, i = [], 0
    while i < len(utterances):
        out.append(utterances[i : i + size])
        if i + size >= len(utterances):
            break
        i += size - overlap
    return out


def render_window(window: list[Utterance]) -> str:
    lines, topic = [], None
    for u in window:
        if u.topic and u.topic != topic:
            topic = u.topic
            lines.append(f"## Topic: {topic}")
        lines.append(f"{u.speaker}: {u.text}")
    return "\n".join(lines)


# ---------- people ----------

def resolve_person(name: str | None, attendees: list[str]) -> str | None:
    """Map 'Priya', 'priya shah', 'Shah' to the attendee 'Priya Shah'. None if no match."""
    if not name:
        return None
    n = name.strip().lower().rstrip(".,")
    for a in attendees:
        al = a.lower()
        if n == al or n in al.split() or al.startswith(n + " "):
            return a
    return None


# ---------- deadlines ----------

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def resolve_deadline(phrase: str | None, meeting_date: date | None) -> str | None:
    """Turn 'Friday', 'next Tuesday', 'Dec 5', 'end of week', 'tomorrow', '2026-12-01'
    into an ISO date relative to the meeting date. Returns None if it can't."""
    if not phrase or not meeting_date:
        return None
    p = phrase.lower().strip()
    if m := re.search(r"\d{4}-\d{2}-\d{2}", p):
        return m.group(0)
    if "today" in p or "eod" in p or "end of day" in p:
        return meeting_date.isoformat()
    if "tomorrow" in p:
        return (meeting_date + timedelta(days=1)).isoformat()
    if re.search(r"end of (the )?week|\beow\b", p):
        return (meeting_date + timedelta(days=(4 - meeting_date.weekday()) % 7)).isoformat()
    if re.search(r"end of (the )?month", p):
        nxt = (meeting_date.replace(day=28) + timedelta(days=4))
        return (nxt - timedelta(days=nxt.day)).isoformat()
    if m := re.search(r"(?:in|within) (\d+) (day|week)s?", p):
        n = int(m[1]) * (7 if m[2] == "week" else 1)
        return (meeting_date + timedelta(days=n)).isoformat()
    for i, wd in enumerate(WEEKDAYS):
        if wd in p:
            if re.search(rf"next (week\s*)?{wd}|{wd} next week", p):
                # "next Tuesday" = Tuesday of the following calendar week
                start_next_week = meeting_date + timedelta(days=7 - meeting_date.weekday())
                return (start_next_week + timedelta(days=i)).isoformat()
            delta = (i - meeting_date.weekday()) % 7 or 7  # the upcoming one, never today
            return (meeting_date + timedelta(days=delta)).isoformat()
    if "next week" in p:
        return (meeting_date + timedelta(days=7 - meeting_date.weekday())).isoformat()
    if m := re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})", p):
        mo, d = MONTHS[m[1]], int(m[2])
        y = meeting_date.year + (1 if mo < meeting_date.month else 0)
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return None
    return None

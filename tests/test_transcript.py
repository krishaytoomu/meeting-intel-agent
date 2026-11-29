from datetime import date

import pytest

from meeting_agent.transcript import parse_transcript, resolve_deadline, resolve_person, windows

from conftest import SAMPLES

MEETING = date(2026, 11, 18)  # a Wednesday


def test_parse_header_and_topics():
    t = parse_transcript((SAMPLES / "line3_downtime_review.txt").read_text())
    assert t.title == "Line 3 Downtime Review"
    assert t.meeting_date == MEETING
    assert t.attendees == ["Priya Shah", "Marcus Lee", "Dana Ortiz", "Sam Okafor"]
    assert t.utterances[0].speaker == "Priya"
    assert t.utterances[0].topic == "Unplanned stops last week"
    assert t.utterances[-1].topic == "Reporting"


def test_attendees_inferred_from_speakers_when_missing():
    t = parse_transcript("Ann: hi\nBo: hello\nAnn: bye")
    assert t.attendees == ["Ann", "Bo"]


def test_windows_overlap_and_cover_everything():
    items = list(range(25))
    ws = windows(items, size=10, overlap=2)
    assert ws[0][-2:] == ws[1][:2]
    assert sorted(set(x for w in ws for x in w)) == items
    with pytest.raises(ValueError):
        windows(items, size=2, overlap=2)


@pytest.mark.parametrize("phrase,expected", [
    ("Friday", "2026-11-20"),
    ("Wednesday", "2026-11-25"),          # never 'today'
    ("next Tuesday", "2026-11-24"),
    ("tomorrow", "2026-11-19"),
    ("today", "2026-11-18"),
    ("end of the week", "2026-11-20"),
    ("Dec 4", "2026-12-04"),
    ("in 2 weeks", "2026-12-02"),
    ("2027-01-15", "2027-01-15"),
    ("sometime soon", None),
])
def test_resolve_deadline(phrase, expected):
    assert resolve_deadline(phrase, MEETING) == expected


def test_resolve_deadline_rolls_into_next_year():
    assert resolve_deadline("Jan 10", date(2026, 12, 20)) == "2027-01-10"


def test_resolve_person():
    people = ["Priya Shah", "Marcus Lee"]
    assert resolve_person("Priya", people) == "Priya Shah"
    assert resolve_person("marcus lee", people) == "Marcus Lee"
    assert resolve_person("Shah", people) == "Priya Shah"
    assert resolve_person("Bob", people) is None

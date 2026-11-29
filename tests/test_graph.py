import json

from openpyxl import load_workbook

from meeting_agent.extractors import RuleExtractor
from meeting_agent.graph import MAX_REPAIRS, run_meeting, validate_extraction
from meeting_agent.render import write_tracker
from meeting_agent.schemas import ActionItem, Decision, SegmentExtraction

from conftest import SAMPLES

TRANSCRIPT = """Title: Tiny Sync
Date: 2026-11-18
Attendees: Priya Shah, Marcus Lee
Priya: We decided to ship on Monday.
Marcus: I'll update the release notes by Friday.
"""


class ScriptedExtractor:
    """Stands in for an LLM: first answer hallucinates, repaired answer is correct."""

    name = "scripted"

    def __init__(self):
        self.repair_calls = 0

    def extract(self, window, attendees):
        return SegmentExtraction(
            decisions=[Decision(text="Ship on Monday", evidence="We decided to ship on Monday.")],
            action_items=[
                ActionItem(task="Update the release notes", owner="Marcus", due="Friday",
                           evidence="I'll update the release notes by Friday."),
                ActionItem(task="Email the customer", owner="Bob", due="Friday",
                           evidence="Bob will email the customer."),  # not in transcript, not an attendee
            ],
        )

    def repair(self, window_text, attendees, previous, issues):
        self.repair_calls += 1
        assert any(i.kind == "no_evidence" for i in issues)
        assert any(i.kind == "unknown_owner" for i in issues)
        return SegmentExtraction(decisions=previous.decisions, action_items=previous.action_items[:1])


def test_validation_flags_hallucinated_item():
    ex = ScriptedExtractor().extract([], [])
    issues = validate_extraction(ex, TRANSCRIPT, ["Priya Shah", "Marcus Lee"])
    kinds = {(i.kind, i.item) for i in issues}
    assert ("no_evidence", "Email the customer") in kinds
    assert ("unknown_owner", "Email the customer") in kinds
    assert not any(i.item == "Update the release notes" for i in issues)


def test_repair_loop_fixes_and_stops():
    ex = ScriptedExtractor()
    st = run_meeting(TRANSCRIPT, ex)
    assert ex.repair_calls == 1 <= MAX_REPAIRS
    assert [a.task for a in st["action_items"]] == ["Update the release notes"]
    a = st["action_items"][0]
    assert a.owner == "Marcus Lee" and a.due_date == "2026-11-20"
    assert any(line.startswith("repair round 1") for line in st["trace"])


class NeverFixes(ScriptedExtractor):
    def repair(self, window_text, attendees, previous, issues):
        self.repair_calls += 1
        return previous


def test_repair_loop_is_bounded_and_unsupported_items_are_dropped():
    ex = NeverFixes()
    st = run_meeting(TRANSCRIPT, ex)
    assert ex.repair_calls == MAX_REPAIRS
    assert "Email the customer" not in [a.task for a in st["action_items"]]


def test_rules_end_to_end_dedupes_restated_item():
    st = run_meeting((SAMPLES / "line3_downtime_review.txt").read_text(), RuleExtractor())
    marcus = [a for a in st["action_items"] if a.owner == "Marcus Lee"]
    # "update the thresholds" is said twice; it must appear once
    assert sum("threshold" in a.task.lower() for a in marcus) == 1
    assert len(st["action_items"]) == 6
    assert len(st["decisions"]) == 3
    assert "Spare parts checklist" in [d.name for d in st["deliverables"]]
    assert "Subject: Recap - Line 3 Downtime Review" in st["recap"]


def test_parallel_windows_on_long_meeting():
    st = run_meeting((SAMPLES / "line3_downtime_review.txt").read_text(), RuleExtractor(), window_size=6, overlap=2)
    assert sum(1 for line in st["trace"] if line.startswith("extract[")) >= 4
    assert len(st["action_items"]) == 6  # overlap duplicates merged


def test_tracker_has_expected_tabs(tmp_path):
    st = run_meeting(TRANSCRIPT, ScriptedExtractor())
    path = write_tracker(tmp_path / "t.xlsx", st["transcript"], st["decisions"], st["action_items"],
                         st["deliverables"], st["review"])
    wb = load_workbook(path)
    assert wb.sheetnames[:3] == ["Action Items", "Decisions", "Deliverables"]
    assert wb["Action Items"]["A2"].value == "Marcus Lee"


def test_cli_writes_outputs(tmp_path, capsys):
    from meeting_agent.cli import main
    main([str(SAMPLES / "app_launch_standup.txt"), "--out", str(tmp_path), "--mode", "rules"])
    data = json.loads((tmp_path / "app_launch_standup.json").read_text())
    assert len(data["action_items"]) == 3
    assert (tmp_path / "app_launch_standup_tracker.xlsx").exists()
    assert "ACTION ITEMS" in capsys.readouterr().out

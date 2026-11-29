"""Outputs: a plain-text recap email and an Excel tracker."""

from __future__ import annotations

from pathlib import Path

from .schemas import ActionItem, Decision, Deliverable, Issue
from .transcript import Transcript


def render_recap(t: Transcript, decisions: list[Decision], actions: list[ActionItem],
                 deliverables: list[Deliverable], review: list[Issue]) -> str:
    when = t.meeting_date.strftime("%b %d, %Y") if t.meeting_date else ""
    lines = [f"Subject: Recap - {t.title}" + (f" ({when})" if when else ""), "",
             f"Hi {', '.join(a.split()[0] for a in t.attendees)},", "",
             "Here's what we decided and who owns what.", ""]
    lines.append("DECISIONS")
    lines += [f"  - {d.text}" for d in decisions] or ["  - None recorded"]
    lines += ["", "ACTION ITEMS"]
    for a in sorted(actions, key=lambda x: (x.due_date or "9999", x.owner or "")):
        due = f" - due {a.due_date}" if a.due_date else (f" - due {a.due}" if a.due else "")
        lines.append(f"  - [{a.owner or 'UNASSIGNED'}] {a.task}{due}")
    if not actions:
        lines.append("  - None recorded")
    if deliverables:
        lines += ["", "DELIVERABLES"]
        lines += [f"  - {d.name} ({d.owner or 'no owner'}{', ' + (d.due_date or d.due) if (d.due_date or d.due) else ''})"
                  for d in deliverables]
    if review:
        lines += ["", "NEEDS A HUMAN CHECK"]
        lines += [f"  - {r.detail}" for r in review]
    lines += ["", "Reply if anything is missing or wrong.", ""]
    return "\n".join(lines)


def write_tracker(path: str | Path, t: Transcript, decisions: list[Decision], actions: list[ActionItem],
                  deliverables: list[Deliverable], review: list[Issue]) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    head = PatternFill("solid", fgColor="1F3864")

    def sheet(ws, headers, rows, widths):
        ws.append(headers)
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), head
        for r in rows:
            ws.append(r)
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"

    meeting = f"{t.title} ({t.meeting_date})" if t.meeting_date else t.title
    ws = wb.active
    ws.title = "Action Items"
    sheet(ws, ["Owner", "Task", "Due", "Due (as said)", "Status", "Topic", "Evidence", "Meeting"],
          [[a.owner or "UNASSIGNED", a.task, a.due_date, a.due, "Open", a.topic, a.evidence, meeting]
           for a in actions], [16, 48, 12, 14, 12, 18, 60, 30])
    dv = DataValidation(type="list", formula1='"Open,In progress,Done,Blocked"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{max(2, len(actions) + 1)}")
    sheet(wb.create_sheet("Decisions"), ["Decision", "Made by", "Topic", "Evidence", "Meeting"],
          [[d.text, d.made_by, d.topic, d.evidence, meeting] for d in decisions], [60, 16, 18, 60, 30])
    sheet(wb.create_sheet("Deliverables"), ["Deliverable", "Owner", "Due", "Evidence", "Meeting"],
          [[d.name, d.owner, d.due_date or d.due, d.evidence, meeting] for d in deliverables], [36, 16, 12, 60, 30])
    if review:
        sheet(wb.create_sheet("Needs Review"), ["Type", "Item", "Problem"],
              [[r.item_type, r.item, r.detail] for r in review], [14, 48, 70])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path

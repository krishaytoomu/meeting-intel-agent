"""Command line: python -m meeting_agent samples/line3_downtime_review.txt --out out/"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .extractors import get_extractor
from .graph import run_meeting
from .render import write_tracker


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Turn a meeting transcript into decisions, action items, "
                                            "a recap email and an Excel tracker.")
    p.add_argument("transcript", type=Path)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--mode", choices=["llm", "rules"], default=None,
                   help="llm (needs MODEL + API key) or rules (offline). Default: llm if MODEL is set.")
    p.add_argument("--trace", action="store_true", help="print each graph step")
    a = p.parse_args(argv)

    extractor = get_extractor(a.mode)
    state = run_meeting(a.transcript.read_text(encoding="utf-8"), extractor)
    stem = a.transcript.stem
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{stem}_recap.txt").write_text(state["recap"], encoding="utf-8")
    xlsx = write_tracker(a.out / f"{stem}_tracker.xlsx", state["transcript"], state["decisions"],
                        state["action_items"], state["deliverables"], state["review"])
    (a.out / f"{stem}.json").write_text(json.dumps({
        "decisions": [d.model_dump() for d in state["decisions"]],
        "action_items": [x.model_dump() for x in state["action_items"]],
        "deliverables": [d.model_dump() for d in state["deliverables"]],
        "needs_review": [r.model_dump() for r in state["review"]],
    }, indent=2), encoding="utf-8")
    if a.trace:
        print("\n".join(state["trace"]), "\n")
    print(state["recap"])
    print(f"Tracker: {xlsx}")


if __name__ == "__main__":
    main()

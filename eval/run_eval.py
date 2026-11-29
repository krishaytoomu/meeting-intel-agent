"""Score the agent against hand-labeled meetings in samples/*.gold.json.

    python eval/run_eval.py              # offline rules baseline
    MODEL=anthropic:claude-sonnet-4-5 python eval/run_eval.py --mode llm

An action item counts as correct when the owner matches and most of the task's content
words match the labeled task. Deadline accuracy is measured on the matched items.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meeting_agent.extractors import get_extractor  # noqa: E402
from meeting_agent.graph import _content, run_meeting  # noqa: E402


def _match(pred: str, gold: str, threshold: float = 0.5) -> bool:
    p, g = _content(pred), _content(gold)
    return bool(p and g) and len(p & g) / len(g) >= threshold


def score(pred_items, gold_items, key, owner_key=None):
    used, tp, due_ok = set(), 0, 0
    for g in gold_items:
        g_text = g if isinstance(g, str) else g[key]
        for i, p in enumerate(pred_items):
            if i in used:
                continue
            if owner_key and getattr(p, "owner", None) != g.get("owner"):
                continue
            if _match(getattr(p, key), g_text):
                used.add(i)
                tp += 1
                if owner_key and getattr(p, "due_date", None) == g.get("due_date"):
                    due_ok += 1
                break
    prec = tp / len(pred_items) if pred_items else 1.0
    rec = tp / len(gold_items) if gold_items else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "pred": len(pred_items), "gold": len(gold_items), "precision": prec,
            "recall": rec, "f1": f1, "due_correct": due_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["llm", "rules"], default=None)
    args = ap.parse_args()
    ex = get_extractor(args.mode)
    totals = {"actions": [0, 0, 0, 0], "decisions": [0, 0, 0]}
    print(f"Extractor: {ex.name}\n")
    print(f"{'meeting':32} {'actions P/R/F1':>18} {'deadlines':>10} {'decisions P/R':>15}")
    for gold_path in sorted((ROOT / "samples").glob("*.gold.json")):
        gold = json.loads(gold_path.read_text())
        transcript = gold_path.with_name(gold_path.name.replace(".gold.json", ".txt"))
        st = run_meeting(transcript.read_text(), ex)
        a = score(st["action_items"], gold["action_items"], "task", owner_key="owner")
        d = score(st["decisions"], gold["decisions"], "text")
        print(f"{transcript.stem:32} {a['precision']:.2f}/{a['recall']:.2f}/{a['f1']:.2f}"
              f"{a['due_correct']:>7}/{a['tp']:<3} {d['precision']:>8.2f}/{d['recall']:.2f}")
        totals["actions"] = [x + y for x, y in zip(totals["actions"], (a["tp"], a["pred"], a["gold"], a["due_correct"]))]
        totals["decisions"] = [x + y for x, y in zip(totals["decisions"], (d["tp"], d["pred"], d["gold"]))]
    tp, pr, go, due = totals["actions"]
    dtp, dpr, dgo = totals["decisions"]
    p, r = tp / pr if pr else 1, tp / go if go else 1
    print(f"\nOverall action items: precision {p:.2f}, recall {r:.2f}, F1 {2*p*r/(p+r) if p+r else 0:.2f}; "
          f"deadlines correct {due}/{tp}")
    print(f"Overall decisions:    precision {dtp/dpr if dpr else 1:.2f}, recall {dtp/dgo if dgo else 1:.2f}")


if __name__ == "__main__":
    main()

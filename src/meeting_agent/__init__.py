"""Meeting Intelligence Agent: turns meeting transcripts into decisions, action items,
deliverables, a recap email, and an Excel tracker, using a LangGraph workflow."""

from .graph import build_graph, run_meeting

__all__ = ["build_graph", "run_meeting"]
__version__ = "0.1.0"
